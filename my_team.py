import heapq  # keeps frontier sorted by lowest cost for pathfinding
import random  # picks a random move if we ever get stuck

import contest.util as util  # helper tools from the pacman game
from contest.capture_agents import CaptureAgent  # base agent class from the game
from contest.game import Directions  # north south east west stop constants
from contest.util import manhattan_distance, nearest_point  # grid distance and rounding helpers


# team creation
def create_team(first_index, second_index, is_red,
                first='OffensiveAgent', second='DefensiveAgent', num_training=0):
    if first == 'OffensiveAgent':  # first agent attacks by default
        agent1 = OffensiveAgent(first_index)
    else:
        agent1 = DefensiveAgent(first_index)

    if second == 'DefensiveAgent':  # second agent defends by default
        agent2 = DefensiveAgent(second_index)
    else:
        agent2 = OffensiveAgent(second_index)

    return [agent1, agent2]


# shared base class for both agents
class SmartCaptureAgent(CaptureAgent):

    def __init__(self, index, time_for_computing=0.1):
        super().__init__(index, time_for_computing)
        self.walls = None  # grid of walls on the map
        self.width = 0
        self.height = 0
        self.mid_x = 0  # x coordinate dividing red and blue sides
        self.home_border = []  # safe tiles along our side of the middle line
        self.dead_ends = set()  # tiles inside one way trap corridors
        self.recent_positions = []  # last few positions to detect oscillation

    def register_initial_state(self, game_state):  # runs once before the game starts
        super().register_initial_state(game_state)
        self.walls = game_state.get_walls()
        self.width = self.walls.width
        self.height = self.walls.height
        self.mid_x = self.width // 2

        if self.red:  # red is on the left half
            border_x = self.mid_x - 1
        else:  # blue is on the right half
            border_x = self.mid_x

        self.home_border = []
        for y in range(1, self.height - 1):  # collect all open tiles along the middle border
            if not self.walls[border_x][y]:
                self.home_border.append((border_x, y))

        self.dead_ends = self._compute_dead_ends()  # find trap corridors once at the start

    def _compute_dead_ends(self):  # peels away one exit tiles to find full dead end hallways
        border_set = set(self.home_border)  # border tiles are safe exits so never mark them as traps
        degree = {}  # counts open exits for each tile
        neighbors_map = {}

        for x in range(1, self.width - 1):
            for y in range(1, self.height - 1):
                if not self.walls[x][y]:
                    nbrs = []
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx = x + dx
                        ny = y + dy
                        if not self.walls[nx][ny]:
                            nbrs.append((nx, ny))
                    neighbors_map[(x, y)] = nbrs
                    degree[(x, y)] = len(nbrs)

        queue = util.Queue()  # queue of dead end tiles to peel back
        dead_ends = set()
        for pos, deg in degree.items():
            if deg <= 1 and pos not in border_set:  # tile with only one way out
                queue.push(pos)
                dead_ends.add(pos)

        while not queue.is_empty():  # keep peeling down the corridor until a junction is reached
            curr = queue.pop()
            for nbr in neighbors_map[curr]:
                if nbr not in dead_ends and nbr not in border_set:
                    degree[nbr] = degree[nbr] - 1
                    if degree[nbr] <= 1:  # neighbor now has only one exit left too
                        dead_ends.add(nbr)
                        queue.push(nbr)

        return dead_ends

    def is_on_home_side(self, pos):  # true if pos is on our half of the map
        x, y = pos
        if self.red:
            return x < self.mid_x
        else:
            return x >= self.mid_x

    def get_successor(self, game_state, action):  # simulates taking action and snaps to grid
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):  # if at a half step move one more time to land on grid
            return successor.generate_successor(self.index, action)
        return successor

    def get_non_stop_actions(self, game_state, agent_index):  # legal moves without standing still
        all_actions = game_state.get_legal_actions(agent_index)
        actions = []
        for a in all_actions:
            if a != Directions.STOP:
                actions.append(a)
        if not actions:
            return all_actions
        return actions

    def closest_distance(self, pos, targets):  # shortest maze distance from pos to any target
        best_dist = float('inf')
        for t in targets:
            d = self.get_maze_distance(pos, t)
            if d < best_dist:
                best_dist = d
        return best_dist

    def a_star_search(self, start_pos, goals, cost_fn=None, max_expansions=600):  # finds safest shortest path to nearest goal
        if not goals:
            return None

        start = (int(round(start_pos[0])), int(round(start_pos[1])))
        goal_set = set()
        for g in goals:
            goal_set.add((int(round(g[0])), int(round(g[1]))))

        if start in goal_set:
            return Directions.STOP

        def heuristic(pos):  # straight grid distance to closest goal
            best_h = float('inf')
            for g in goal_set:
                h = abs(pos[0] - g[0]) + abs(pos[1] - g[1])
                if h < best_h:
                    best_h = h
            return best_h

        frontier = []  # priority queue holding total score cost so far tile and first move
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
            f_val, g, curr, first_action = heapq.heappop(frontier)
            if curr in goal_set:  # reached a goal so return the first step that started this path
                return first_action

            if g > best_g.get(curr, float('inf')):  # skip if we already found a cheaper way here
                continue

            expansions = expansions + 1
            for action, (dx, dy) in directions:
                nx = curr[0] + dx
                ny = curr[1] + dy
                if self.walls[nx][ny]:
                    continue

                nxt = (nx, ny)
                if cost_fn is not None:  # ask custom cost function how risky this tile is
                    step_cost = cost_fn(nxt)
                else:
                    step_cost = 1.0

                if step_cost >= 1e9:  # huge cost means never step on this tile
                    continue

                new_g = g + step_cost
                if new_g < best_g.get(nxt, float('inf')):  # found a cheaper path to neighbor
                    best_g[nxt] = new_g
                    f = new_g + heuristic(nxt)
                    if first_action is None:
                        act = action
                    else:
                        act = first_action
                    heapq.heappush(frontier, (f, new_g, nxt, act))

        return None

    def predict_ghost_next_probs(self, game_state, ghost_index, my_pos):
        """
        Predicts the probability of each adjacent tile being the ghost's next position
        using its last direction and whether a move brings it closer to us.
        """
        opp_state = game_state.get_agent_state(ghost_index)
        gpos = nearest_point(opp_state.get_position())  # snap ghost position to grid
        gx = int(round(gpos[0]))
        gy = int(round(gpos[1]))

        curr_dir = None  # last movement direction of the ghost
        if opp_state.configuration is not None:
            curr_dir = opp_state.configuration.direction

        dir_vectors = {  # step offsets for each cardinal direction
            Directions.NORTH: (0, 1),
            Directions.SOUTH: (0, -1),
            Directions.EAST: (1, 0),
            Directions.WEST: (-1, 0),
        }

        rev_dir = None  # opposite direction (turning back)
        if curr_dir in Directions.REVERSE:
            rev_dir = Directions.REVERSE[curr_dir]

        curr_dist_to_me = manhattan_distance((gx, gy), my_pos)  # current distance from ghost to us
        weights = {}  # unnormalized score for each open neighbor tile
        total_weight = 0.0

        for direction_name, (dx, dy) in dir_vectors.items():
            nx = gx + dx
            ny = gy + dy
            if self.walls[nx][ny]:  # ignore walls
                continue

            nxt = (nx, ny)
            w = 1.0  # base weight for any legal neighbor

            # ghosts usually keep moving forward instead of reversing
            if direction_name == curr_dir:
                w = w + 2.0
            elif direction_name == rev_dir:
                w = w - 0.5

            # active ghosts are likely to step closer to our pacman
            if manhattan_distance(nxt, my_pos) < curr_dist_to_me:
                w = w + 3.0

            if w < 0.1:  # keep a small positive floor so no legal move is zeroed out
                w = 0.1

            weights[nxt] = w
            total_weight = total_weight + w

        probs = {}  # normalize step 1 weights so all probabilities sum to 1
        if total_weight > 0:
            for tile, w in weights.items():
                probs[tile] = w / total_weight

        # 2-step Markov transition: propagate half of step 1 risk to open neighbors
        probs_2step = {}
        # We add 0.5 of p1 to each open neighbor of tile to simulate the ghost's 2-step transition probabilities
        for tile, p1 in probs.items():
            probs_2step[tile] = p1
            open_nbrs = []
            # We add 0.5 of p1 to each open neighbor of tile to simulate the ghost's 2-step transition probabilities
            for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nx = tile[0] + dx
                ny = tile[1] + dy
                # if the neighbor is not a wall, it is a potential next position for the ghost and it is normalized
                if not self.walls[nx][ny]:
                    open_nbrs.append((nx, ny))

            if open_nbrs:
                spread = 0.5 * p1 / len(open_nbrs)
                for nbr in open_nbrs:
                    if nbr in probs_2step:
                        probs_2step[nbr] = probs_2step[nbr] + spread
                    else:
                        probs_2step[nbr] = spread

        return probs_2step

    def _choose_offensive_action(self, game_state):  # shared offensive A* logic
        my_state = game_state.get_agent_state(self.index)
        my_pos = nearest_point(my_state.get_position())
        carrying = my_state.num_carrying  # dots we are holding right now

        # track recent positions to detect back-and-forth oscillation
        self.recent_positions.append(my_pos)
        if len(self.recent_positions) > 6:
            self.recent_positions.pop(0)
        oscillating = len(self.recent_positions) >= 4 and len(set(self.recent_positions)) <= 2

        food_list = self.get_food(game_state).as_list()
        capsules = self.get_capsules(game_state)
        opponents = self.get_opponents(game_state)

        ghost_positions = []  # visible non scared enemy ghosts
        predicted_danger = {}  # predicted probability of a ghost stepping onto each tile
        closest_ghost_dist = float('inf')
        all_enemies_scared = True  # true if every enemy has plenty of scared time left

        for idx in opponents:
            opp = game_state.get_agent_state(idx)
            # if any ghost is not scared, all_enemies_scared becomes False
            if opp.scared_timer <= 8:
                all_enemies_scared = False
            if not opp.is_pacman and opp.get_position() is not None and opp.scared_timer <= 1:
                gpos = nearest_point(opp.get_position())
                dist = self.get_maze_distance(my_pos, gpos)
                ghost_positions.append(gpos)
                if dist < closest_ghost_dist:
                    closest_ghost_dist = dist

                # add predicted 1-step and 2-step probabilities of this ghost to our danger map
                next_probs = self.predict_ghost_next_probs(game_state, idx, my_pos)
                for tile, prob in next_probs.items():
                    if tile in predicted_danger:
                        predicted_danger[tile] = predicted_danger[tile] + prob
                    else:
                        predicted_danger[tile] = prob

        time_left = game_state.data.timeleft // 4  # rough number of moves left in game
        dist_to_home = self.closest_distance(my_pos, self.home_border)

        # carry more dots per trip while enemy ghosts are scared
        if all_enemies_scared:
            carry_limit = 10
        else:
            carry_limit = 6

        should_return = False  # decide when to bank our carried dots at home
        if len(food_list) <= 2:  # almost all food eaten so go home to win
            should_return = True
        elif carrying >= carry_limit:  # holding enough dots so cash them in
            should_return = True
        elif carrying >= 1 and time_left <= dist_to_home + 8:  # clock running out so rush home
            should_return = True
        elif carrying >= 2 and closest_ghost_dist <= 5:  # ghost nearby while carrying dots
            should_return = True

        threatened = closest_ghost_dist <= 6  # true when an active ghost is close

        def offensive_cost(pos):  # adds extra cost near ghosts and inside dead ends
            cost = 1.0
            for gpos in ghost_positions:
                d = manhattan_distance(pos, gpos)
                if d == 0:
                    return 1e9  # never step onto a ghost
                elif d == 1:
                    cost = cost + 200.0
                elif d == 2:
                    cost = cost + 50.0
                elif d <= 4:
                    cost = cost + 12.0
            if pos in predicted_danger:
                cost = cost + predicted_danger[pos] * 120.0  # avoid tiles where ghost will probably move next
            if threatened and pos in self.dead_ends and not self.is_on_home_side(pos):
                cost = cost + 40.0  # avoid getting cornered in a dead end
            if oscillating and pos in self.recent_positions:
                cost = cost + 15.0  # discourage repeating the same 2 tiles
            return cost

        action = None
        if should_return:
            # filter out border tiles guarded within 2 steps by an active ghost
            border_targets = self.home_border
            if ghost_positions:
                safe_borders = []
                for b in self.home_border:
                    if self.closest_distance(b, ghost_positions) > 2:
                        safe_borders.append(b)
                if safe_borders:
                    border_targets = safe_borders
            action = self.a_star_search(my_pos, border_targets, cost_fn=offensive_cost)
        elif capsules and (threatened or self.closest_distance(my_pos, capsules) <= 3):
            action = self.a_star_search(my_pos, capsules, cost_fn=offensive_cost)
        elif food_list:
            safe_food = []  # skip food inside dead ends if a ghost is nearby
            for f in food_list:
                if not (threatened and f in self.dead_ends):
                    safe_food.append(f)

            if safe_food:
                candidates = safe_food
            else:
                candidates = food_list

            food_with_dist = []  # pair each food with its distance to find nearest eight
            for f in candidates:
                d = self.get_maze_distance(my_pos, f)
                food_with_dist.append((d, f))
            food_with_dist.sort()

            targets = []
            for d, f in food_with_dist[:8]:
                targets.append(f)

            action = self.a_star_search(my_pos, targets, cost_fn=offensive_cost)

        if action is not None and action in game_state.get_legal_actions(self.index):
            return action

        # fallback if path search is blocked pick move farthest from ghosts
        legal = self.get_non_stop_actions(game_state, self.index)
        if ghost_positions:
            best_action = legal[0]
            best_ghost_dist = -1.0
            for a in legal:
                next_pos = nearest_point(self.get_successor(game_state, a).get_agent_position(self.index))
                d = self.closest_distance(next_pos, ghost_positions)
                if d > best_ghost_dist:
                    best_ghost_dist = d
                    best_action = a
            return best_action

        return random.choice(legal)


# attacker agent
class OffensiveAgent(SmartCaptureAgent):

    def choose_action(self, game_state):  # picks best attacking move each turn
        my_state = game_state.get_agent_state(self.index)
        my_pos = nearest_point(my_state.get_position())

        # opportunistic defense: if on our side and not scared, eat nearby invader
        if self.is_on_home_side(my_pos) and my_state.scared_timer == 0:
            for idx in self.get_opponents(game_state):
                opp = game_state.get_agent_state(idx)
                if opp.is_pacman and opp.get_position() is not None:
                    inv_pos = nearest_point(opp.get_position())
                    if self.get_maze_distance(my_pos, inv_pos) <= 4:  # chase only if within 4 steps
                        action = self.a_star_search(
                            my_pos,
                            [inv_pos],
                            cost_fn=lambda p: 1.0 if self.is_on_home_side(p) else 1e9,  # stay on our side
                        )
                        if action is not None and action != Directions.STOP:
                            return action

        return self._choose_offensive_action(game_state)


# defender agent
class DefensiveAgent(SmartCaptureAgent):

    def __init__(self, index, time_for_computing=0.1):
        super().__init__(index, time_for_computing)
        self.last_eaten_food = None  # remembers where an unseen invader last ate our food
        self.patrol_target = None  # current border patrol point when idle

    def _update_last_eaten_food(self, game_state):  # checks if any defended dot vanished since last turn
        prev_obs = self.get_previous_observation()
        if prev_obs is not None:
            prev_food = set(self.get_food_you_are_defending(prev_obs).as_list())
            curr_food = set(self.get_food_you_are_defending(game_state).as_list())
            for f in prev_food:
                if f not in curr_food:
                    self.last_eaten_food = f
                    return

    def choose_action(self, game_state):  # picks best defending move each turn
        self._update_last_eaten_food(game_state)

        my_state = game_state.get_agent_state(self.index)
        my_pos = nearest_point(my_state.get_position())
        opponents = self.get_opponents(game_state)

        closest_inv_pos = None  # closest visible invader on our side
        closest_inv_dist = float('inf')
        any_invader_present = False
        enemies_scared = True

        for idx in opponents:
            opp = game_state.get_agent_state(idx)
            if opp.scared_timer <= 10:
                enemies_scared = False
            if opp.is_pacman:
                any_invader_present = True
                if opp.get_position() is not None:
                    pos = nearest_point(opp.get_position())
                    dist = self.get_maze_distance(my_pos, pos)
                    if dist < closest_inv_dist:
                        closest_inv_dist = dist
                        closest_inv_pos = pos

        if not any_invader_present or my_pos == self.last_eaten_food:  # clear old food alert once safe or checked
            self.last_eaten_food = None

        # opportunistic offense: if no invaders and (enemies scared or losing late game), help attack
        time_left = game_state.data.timeleft // 4
        if not any_invader_present and (enemies_scared or (self.get_score(game_state) < 0 and time_left < 80)):
            return self._choose_offensive_action(game_state)

        # if scared keep a safe two step distance from visible invader
        if my_state.scared_timer > 0 and closest_inv_pos is not None:
            legal = self.get_non_stop_actions(game_state, self.index)
            best_action = None
            best_diff = float('inf')
            for a in legal:
                next_pos = nearest_point(self.get_successor(game_state, a).get_agent_position(self.index))
                if self.is_on_home_side(next_pos):
                    diff = abs(self.get_maze_distance(next_pos, closest_inv_pos) - 2)
                    if diff < best_diff:
                        best_diff = diff
                        best_action = a
            if best_action is not None:
                return best_action

        def home_only_cost(pos):  # keeps defender on our side of the map
            if self.is_on_home_side(pos):
                return 1.0
            else:
                return 1e9

        # chase visible invader directly
        if closest_inv_pos is not None and my_state.scared_timer == 0:
            action = self.a_star_search(my_pos, [closest_inv_pos], cost_fn=home_only_cost)
            if action is not None:
                return action

        # otherwise head toward where an unseen invader just ate our food
        if self.last_eaten_food is not None and any_invader_present:
            action = self.a_star_search(my_pos, [self.last_eaten_food], cost_fn=home_only_cost)
            if action is not None:
                return action

        # otherwise patrol between border tiles closest to our remaining food
        defended_food = self.get_food_you_are_defending(game_state).as_list()
        if defended_food and self.home_border:
            if self.patrol_target is None or my_pos == self.patrol_target:  # pick a new patrol point when reached
                border_with_dist = []  # pair each border tile with its distance to nearest food
                for b in self.home_border:
                    d = self.closest_distance(b, defended_food)
                    border_with_dist.append((d, b))
                border_with_dist.sort()  # sort from closest to farthest

                top_choices = []  # keep the 3 border tiles closest to our food
                limit = min(3, len(border_with_dist))
                for i in range(limit):
                    top_choices.append(border_with_dist[i][1])

                other_choices = []  # avoid picking the exact same patrol point twice in a row
                for b in top_choices:
                    if b != self.patrol_target:
                        other_choices.append(b)

                if other_choices:
                    self.patrol_target = random.choice(other_choices)
                else:
                    self.patrol_target = random.choice(top_choices)

            if my_pos != self.patrol_target:  # walk toward the selected patrol border tile
                action = self.a_star_search(my_pos, [self.patrol_target], cost_fn=home_only_cost)
                if action is not None:
                    return action

        # fallback pick a random move that stays on our side
        legal = self.get_non_stop_actions(game_state, self.index)
        home_legal = []
        for a in legal:
            next_pos = nearest_point(self.get_successor(game_state, a).get_agent_position(self.index))
            if self.is_on_home_side(next_pos):
                home_legal.append(a)

        if home_legal:
            return random.choice(home_legal)
        return random.choice(legal)
