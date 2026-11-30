# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes.

import heapq
import random
import time

import contest.util as util
from contest.capture_agents import CaptureAgent
from contest.game import Actions, Directions
from contest.util import manhattan_distance, nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveAgent', second='DefensiveAgent', num_training=0):
    """
    Create the team of two agents:
    - first: prioritizes offense (OffensiveAgent)
    - second: prioritizes defense (DefensiveAgent)
    """
    return [eval(first)(first_index), eval(second)(second_index)]


########################
# Base Class & Helpers #
########################

class SmartCaptureAgent(CaptureAgent):
    """
    Base class providing shared algorithms from the AI course:
    - Topic 3 (Planning as Search): BFS to precompute home border & dead-end corridors.
    - Topic 4 (Heuristic Search): A* search with admissible/consistent Manhattan heuristic.
    - Topic 5 (Adversarial Search I): Depth-limited Minimax with Alpha-Beta pruning.
    """

    def __init__(self, index, time_for_computing=0.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.walls = None
        self.width = 0
        self.height = 0
        self.mid_x = 0
        self.home_border = []
        self.dead_ends = set()

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.start = game_state.get_agent_position(self.index)
        self.walls = game_state.get_walls()
        self.width = self.walls.width
        self.height = self.walls.height
        self.mid_x = self.width // 2

        # Compute home border x-coordinate (red is left, blue is right)
        border_x = self.mid_x - 1 if self.red else self.mid_x
        self.home_border = [
            (border_x, y)
            for y in range(1, self.height - 1)
            if not self.walls[border_x][y]
        ]

        # Topic 3 (BFS / Graph Pruning): identify dead-end corridor tiles
        self.dead_ends = self._compute_dead_ends()

    def _compute_dead_ends(self):
        """
        Iteratively prune degree-1 tiles (excluding border tiles) using a BFS-style queue
        to identify dead-end corridors where a Pacman can be trapped by a ghost.
        """
        border_set = set(self.home_border)
        degree = {}
        neighbors_map = {}

        for x in range(1, self.width - 1):
            for y in range(1, self.height - 1):
                if not self.walls[x][y]:
                    nbrs = []
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = x + dx, y + dy
                        if not self.walls[nx][ny]:
                            nbrs.append((nx, ny))
                    neighbors_map[(x, y)] = nbrs
                    degree[(x, y)] = len(nbrs)

        queue = util.Queue()
        dead_ends = set()
        for pos, deg in degree.items():
            if deg <= 1 and pos not in border_set:
                queue.push(pos)
                dead_ends.add(pos)

        while not queue.is_empty():
            curr = queue.pop()
            for nbr in neighbors_map[curr]:
                if nbr not in dead_ends and nbr not in border_set:
                    degree[nbr] -= 1
                    if degree[nbr] <= 1:
                        dead_ends.add(nbr)
                        queue.push(nbr)

        return dead_ends

    def is_on_home_side(self, pos):
        x, _ = pos
        return (x < self.mid_x) if self.red else (x >= self.mid_x)

    def get_successor(self, game_state, action):
        """Generate successor state snapped to the grid if at a half-step."""
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            return successor.generate_successor(self.index, action)
        return successor

    def a_star_search(self, start_pos, goals, cost_fn=None, max_expansions=600):
        """
        Topic 4 (Heuristic Search): A* Search.
        Uses Manhattan distance to the nearest goal as an admissible and consistent
        heuristic h(n) <= true_maze_distance(n, goal) on a 4-connected grid.
        Returns the first action along the optimal path, or None if unreachable.
        """
        if not goals:
            return None

        start = (int(round(start_pos[0])), int(round(start_pos[1])))
        goal_set = {(int(round(g[0])), int(round(g[1]))) for g in goals}
        if start in goal_set:
            return Directions.STOP

        def heuristic(pos):
            return min(abs(pos[0] - g[0]) + abs(pos[1] - g[1]) for g in goal_set)

        # Priority queue items: (f_score, g_score, pos, first_action)
        frontier = []
        heapq.heappush(frontier, (heuristic(start), 0.0, start, None))
        best_g = {start: 0.0}
        expansions = 0

        directions = [
            (Directions.NORTH, (0, 1)),
            (Directions.SOUTH, (0, -1)),
            (Directions.EAST, (1, 0)),
            (Directions.WEST, (-1, 0)),
        ]

        while frontier and expansions < max_expansions:
            _, g, curr, first_action = heapq.heappop(frontier)
            if curr in goal_set:
                return first_action

            if g > best_g.get(curr, float('inf')):
                continue

            expansions += 1
            for action, (dx, dy) in directions:
                nx, ny = curr[0] + dx, curr[1] + dy
                if self.walls[nx][ny]:
                    continue
                nxt = (nx, ny)
                step_cost = cost_fn(nxt) if cost_fn else 1.0
                if step_cost >= 1e9:
                    continue
                new_g = g + step_cost
                if new_g < best_g.get(nxt, float('inf')):
                    best_g[nxt] = new_g
                    f = new_g + heuristic(nxt)
                    act = action if first_action is None else first_action
                    heapq.heappush(frontier, (f, new_g, nxt, act))

        return None

    def alpha_beta_search(self, game_state, opponent_index, depth, eval_fn, deadline):
        """
        Topic 5 (Adversarial Search I): Depth-limited Minimax with Alpha-Beta Pruning.
        Models a 2-agent local game between our agent (MAX) and the nearest visible
        opponent (MIN).
        """
        def max_value(state, d, alpha, beta):
            if d == 0 or state.is_over() or time.time() > deadline:
                return eval_fn(state), None

            actions = [a for a in state.get_legal_actions(self.index) if a != Directions.STOP]
            if not actions:
                actions = state.get_legal_actions(self.index)

            best_val = float('-inf')
            best_act = actions[0]
            for action in actions:
                succ = state.generate_successor(self.index, action)
                val, _ = min_value(succ, d - 1, alpha, beta)
                if val > best_val:
                    best_val = val
                    best_act = action
                if best_val >= beta:
                    return best_val, best_act
                alpha = max(alpha, best_val)
            return best_val, best_act

        def min_value(state, d, alpha, beta):
            if d == 0 or state.is_over() or time.time() > deadline:
                return eval_fn(state), None

            # Opponent may not be observable if it moved out of range or respawned
            if state.get_agent_position(opponent_index) is None:
                return eval_fn(state), None

            actions = [a for a in state.get_legal_actions(opponent_index) if a != Directions.STOP]
            if not actions:
                actions = state.get_legal_actions(opponent_index)

            best_val = float('inf')
            best_act = actions[0]
            for action in actions:
                succ = state.generate_successor(opponent_index, action)
                val, _ = max_value(succ, d - 1, alpha, beta)
                if val < best_val:
                    best_val = val
                    best_act = action
                if best_val <= alpha:
                    return best_val, best_act
                beta = min(beta, best_val)
            return best_val, best_act

        _, chosen = max_value(game_state, depth, float('-inf'), float('inf'))
        return chosen


###################
# Offensive Agent #
###################

class OffensiveAgent(SmartCaptureAgent):
    """
    Prioritizes offense:
    1. Uses Alpha-Beta Pruning (Topic 5) when an active ghost is within 4 steps.
    2. Uses A* Search (Topic 4) with ghost-risk & dead-end penalties to collect food,
       grab power capsules when threatened, and return to the nearest home border tile
       once carrying enough dots or when time is running low.
    """

    def choose_action(self, game_state):
        deadline = time.time() + 0.70
        my_state = game_state.get_agent_state(self.index)
        my_pos = nearest_point(my_state.get_position())
        carrying = my_state.num_carrying

        food_list = self.get_food(game_state).as_list()
        capsules = self.get_capsules(game_state)
        opponents = self.get_opponents(game_state)

        # Identify visible active (non-scared) ghosts
        active_ghosts = []
        for idx in opponents:
            opp = game_state.get_agent_state(idx)
            if not opp.is_pacman and opp.get_position() is not None and opp.scared_timer <= 1:
                dist = self.get_maze_distance(my_pos, nearest_point(opp.get_position()))
                active_ghosts.append((idx, nearest_point(opp.get_position()), dist))
        active_ghosts.sort(key=lambda x: x[2])

        # 1. Close-quarters evasion: Alpha-Beta Pruning against closest active ghost
        if active_ghosts and active_ghosts[0][2] <= 4 and not self.is_on_home_side(my_pos):
            closest_ghost_idx = active_ghosts[0][0]
            action = self.alpha_beta_search(
                game_state,
                opponent_index=closest_ghost_idx,
                depth=4,
                eval_fn=lambda s: self._offensive_eval(s),
                deadline=deadline,
            )
            if action is not None:
                return action

        # 2. Decide target goals for A* Search
        time_left = game_state.data.timeleft // 4  # approx moves left per agent
        dist_to_home = min(self.get_maze_distance(my_pos, b) for b in self.home_border)

        should_return = (
            len(food_list) <= 2
            or (carrying >= 5)
            or (carrying >= 1 and time_left <= dist_to_home + 8)
            or (carrying >= 2 and active_ghosts and active_ghosts[0][2] <= 5)
        )

        # Risk-aware step cost for A*
        ghost_positions = [g[1] for g in active_ghosts]
        threatened = bool(active_ghosts and active_ghosts[0][2] <= 6)

        def offensive_cost(pos):
            cost = 1.0
            for gpos in ghost_positions:
                d = manhattan_distance(pos, gpos)
                if d == 0:
                    return 1e9
                elif d == 1:
                    cost += 200.0
                elif d == 2:
                    cost += 50.0
                elif d <= 4:
                    cost += 12.0
            if threatened and pos in self.dead_ends and not self.is_on_home_side(pos):
                cost += 40.0
            return cost

        action = None
        if should_return:
            action = self.a_star_search(my_pos, self.home_border, cost_fn=offensive_cost)
        elif threatened and capsules:
            action = self.a_star_search(my_pos, capsules, cost_fn=offensive_cost)
        elif food_list:
            # Prefer safe food not inside dead ends when threatened
            safe_food = [f for f in food_list if not (threatened and f in self.dead_ends)]
            targets = safe_food if safe_food else food_list
            # Limit goal set to nearest 8 foods for fast heuristic evaluation
            targets = sorted(targets, key=lambda f: self.get_maze_distance(my_pos, f))[:8]
            action = self.a_star_search(my_pos, targets, cost_fn=offensive_cost)

        if action is not None and action in game_state.get_legal_actions(self.index):
            return action

        # 3. Fallback: pick legal action maximizing _offensive_eval
        legal = [a for a in game_state.get_legal_actions(self.index) if a != Directions.STOP]
        if not legal:
            legal = game_state.get_legal_actions(self.index)
        return max(legal, key=lambda a: self._offensive_eval(self.get_successor(game_state, a)))

    def _offensive_eval(self, game_state):
        """Adversarial state evaluation function for Alpha-Beta and fallback."""
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        if my_pos is None:
            return -10000.0
        my_pos = nearest_point(my_pos)

        # If we respawned back at start, heavily penalize
        if my_pos == self.start and my_state.num_carrying == 0 and self.get_score(game_state) <= 0:
            score_val = -500.0
        else:
            score_val = 0.0

        food_list = self.get_food(game_state).as_list()
        capsules = self.get_capsules(game_state)
        carrying = my_state.num_carrying

        score_val += self.get_score(game_state) * 120.0
        score_val -= len(food_list) * 20.0

        dist_home = min(self.get_maze_distance(my_pos, b) for b in self.home_border)
        if carrying > 0:
            score_val -= dist_home * (2.5 * carrying)

        if food_list:
            min_food = min(self.get_maze_distance(my_pos, f) for f in food_list)
            score_val -= min_food * 1.5

        if capsules:
            min_cap = min(self.get_maze_distance(my_pos, c) for c in capsules)
            score_val -= min_cap * 1.0

        # Active ghost avoidance
        for idx in self.get_opponents(game_state):
            opp = game_state.get_agent_state(idx)
            if not opp.is_pacman and opp.get_position() is not None and opp.scared_timer <= 1:
                g_dist = self.get_maze_distance(my_pos, nearest_point(opp.get_position()))
                if g_dist <= 1:
                    score_val -= 1000.0
                elif g_dist <= 4:
                    score_val -= (5 - g_dist) * 60.0

        if my_pos in self.dead_ends and not self.is_on_home_side(my_pos):
            score_val -= 15.0

        return score_val


###################
# Defensive Agent #
###################

class DefensiveAgent(SmartCaptureAgent):
    """
    Prioritizes defense:
    1. Bayesian Belief Tracking (Topic 7/8 probabilistic state estimation + food-eaten
       logic inference) to track opponents even when outside the 5-square vision radius.
    2. Uses Alpha-Beta Pruning (Topic 5) when an invader is visible within 5 steps to cut
       off its escape to the border or capsules.
    3. Uses A* Search (Topic 4) to intercept inferred invaders or patrol the highest-value
       defensive border choke point.
    """

    def __init__(self, index, time_for_computing=0.1):
        super().__init__(index, time_for_computing)
        self.beliefs = {}
        self.legal_positions = []
        self.patrol_points = []

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.legal_positions = [
            (x, y)
            for x in range(1, self.width - 1)
            for y in range(1, self.height - 1)
            if not self.walls[x][y]
        ]

        # Initialize uniform beliefs over opponent starting positions
        for idx in self.get_opponents(game_state):
            b = util.Counter()
            init_pos = game_state.get_initial_agent_position(idx)
            if init_pos is not None:
                b[nearest_point(init_pos)] = 1.0
            else:
                for p in self.legal_positions:
                    b[p] = 1.0
                b.normalize()
            self.beliefs[idx] = b

        # Strategic patrol points near the center border
        if self.home_border:
            mid_idx = len(self.home_border) // 2
            self.patrol_points = [
                self.home_border[max(0, mid_idx - 2)],
                self.home_border[mid_idx],
                self.home_border[min(len(self.home_border) - 1, mid_idx + 2)],
            ]

    def _update_beliefs(self, game_state):
        """
        Bayesian filter update per opponent:
        - Exact position if observable (<= 5 Manhattan distance).
        - Otherwise transition + noisy distance likelihood update.
        - Plus food-eaten deduction from previous observation.
        """
        my_pos = nearest_point(game_state.get_agent_position(self.index))
        noisy_dists = game_state.get_agent_distances()

        # Check if any defended food was eaten since the previous turn
        eaten_food = []
        prev_obs = self.get_previous_observation()
        if prev_obs is not None:
            prev_food = set(self.get_food_you_are_defending(prev_obs).as_list())
            curr_food = set(self.get_food_you_are_defending(game_state).as_list())
            eaten_food = list(prev_food - curr_food)

        for idx in self.get_opponents(game_state):
            opp_state = game_state.get_agent_state(idx)
            exact_pos = opp_state.get_position()

            if exact_pos is not None:
                new_b = util.Counter()
                new_b[nearest_point(exact_pos)] = 1.0
                self.beliefs[idx] = new_b
                continue

            # Transition step: diffuse probability to adjacent legal tiles
            prev_b = self.beliefs[idx]
            trans_b = util.Counter()
            for pos, prob in prev_b.items():
                if prob <= 0:
                    continue
                nbrs = Actions.get_legal_neighbors(pos, self.walls)
                share = prob / len(nbrs)
                for n in nbrs:
                    trans_b[n] += share

            # Observation step: multiply by P(noisy_dist | true_dist)
            obs_b = util.Counter()
            noisy_d = noisy_dists[idx]
            for pos, prob in trans_b.items():
                if prob <= 0:
                    continue
                true_d = manhattan_distance(my_pos, pos)
                likelihood = game_state.get_distance_prob(true_d, noisy_d)
                # Consistent with is_pacman flag
                pos_is_home_for_them = not self.is_on_home_side(pos)
                if opp_state.is_pacman == pos_is_home_for_them:
                    likelihood = 0.0
                obs_b[pos] = prob * likelihood

            if obs_b.total_count() == 0:
                # Reset to uniform consistent with is_pacman
                for pos in self.legal_positions:
                    if opp_state.is_pacman == self.is_on_home_side(pos):
                        obs_b[pos] = 1.0
            obs_b.normalize()

            # Food-eaten logical deduction: if food vanished and opponent is a Pacman,
            # boost belief strongly at the eaten food location(s)
            if eaten_food and opp_state.is_pacman:
                for fpos in eaten_food:
                    obs_b[fpos] += 5.0
                obs_b.normalize()

            self.beliefs[idx] = obs_b

    def choose_action(self, game_state):
        deadline = time.time() + 0.70
        self._update_beliefs(game_state)

        my_state = game_state.get_agent_state(self.index)
        my_pos = nearest_point(my_state.get_position())
        opponents = self.get_opponents(game_state)

        # 1. Check for visible invaders on our side
        visible_invaders = []
        for idx in opponents:
            opp = game_state.get_agent_state(idx)
            if opp.is_pacman and opp.get_position() is not None:
                pos = nearest_point(opp.get_position())
                dist = self.get_maze_distance(my_pos, pos)
                visible_invaders.append((idx, pos, dist))
        visible_invaders.sort(key=lambda x: x[2])

        # If scared, keep safe distance (2 steps) instead of colliding
        if my_state.scared_timer > 0 and visible_invaders:
            inv_pos = visible_invaders[0][1]
            legal = [
                a for a in game_state.get_legal_actions(self.index)
                if a != Directions.STOP and self.is_on_home_side(
                    nearest_point(self.get_successor(game_state, a).get_agent_position(self.index))
                )
            ]
            if legal:
                return max(
                    legal,
                    key=lambda a: abs(
                        self.get_maze_distance(
                            nearest_point(self.get_successor(game_state, a).get_agent_position(self.index)),
                            inv_pos,
                        ) - 2
                    ) * -1,
                )

        # 2. Close-quarters interception: Alpha-Beta Pruning against closest visible invader
        if visible_invaders and visible_invaders[0][2] <= 5 and my_state.scared_timer == 0:
            inv_idx = visible_invaders[0][0]
            action = self.alpha_beta_search(
                game_state,
                opponent_index=inv_idx,
                depth=4,
                eval_fn=lambda s: self._defensive_eval(s, inv_idx),
                deadline=deadline,
            )
            if action is not None:
                return action

        # 3. A* interception of unseen invader (using Bayesian belief MAP estimate)
        def home_only_cost(pos):
            return 1.0 if self.is_on_home_side(pos) else 1e9

        invader_targets = []
        for idx in opponents:
            opp = game_state.get_agent_state(idx)
            if opp.is_pacman:
                most_likely_pos = self.beliefs[idx].arg_max()
                if most_likely_pos is not None and self.is_on_home_side(most_likely_pos):
                    invader_targets.append(most_likely_pos)

        if invader_targets:
            action = self.a_star_search(my_pos, invader_targets, cost_fn=home_only_cost)
            if action is not None:
                return action

        # 4. Strategic Patrol: guard border point closest to the most threatened defended food
        defended_food = self.get_food_you_are_defending(game_state).as_list()
        if defended_food and self.home_border:
            # Find border tile closest to remaining defended food & opponent belief
            opp_est = [self.beliefs[idx].arg_max() for idx in opponents if self.beliefs[idx].arg_max() is not None]
            best_border = min(
                self.home_border,
                key=lambda b: (
                    sum(self.get_maze_distance(b, o) for o in opp_est) / max(1, len(opp_est))
                    + 0.3 * min(self.get_maze_distance(b, f) for f in defended_food)
                ),
            )
            if my_pos != best_border:
                action = self.a_star_search(my_pos, [best_border], cost_fn=home_only_cost)
                if action is not None:
                    return action

        # 5. Fallback: stay on home side and avoid stopping/reversing erratically
        legal = [a for a in game_state.get_legal_actions(self.index) if a != Directions.STOP]
        if not legal:
            legal = game_state.get_legal_actions(self.index)
        home_legal = [
            a for a in legal
            if self.is_on_home_side(
                nearest_point(self.get_successor(game_state, a).get_agent_position(self.index))
            )
        ]
        choices = home_legal if home_legal else legal
        return random.choice(choices)

    def _defensive_eval(self, game_state, target_idx):
        """Adversarial evaluation for DefensiveAgent in Alpha-Beta."""
        my_state = game_state.get_agent_state(self.index)
        my_pos = nearest_point(my_state.get_position())
        opp_state = game_state.get_agent_state(target_idx)
        opp_pos = opp_state.get_position()

        score_val = 0.0
        if not self.is_on_home_side(my_pos):
            score_val -= 500.0

        # If invader was eaten (no longer pacman or back at start), huge reward!
        if not opp_state.is_pacman or opp_pos is None:
            score_val += 1000.0
        else:
            dist = self.get_maze_distance(my_pos, nearest_point(opp_pos))
            score_val -= dist * 20.0
            # Reward being between the invader and our border
            opp_border_dist = min(self.get_maze_distance(nearest_point(opp_pos), b) for b in self.home_border)
            score_val += opp_border_dist * 3.0

        score_val += self.get_score(game_state) * 10.0
        return score_val
