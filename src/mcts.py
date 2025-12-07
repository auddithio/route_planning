import math
import random
import numpy as np

from simulation import immediate_reward, update_population

# some hyperparams to tune later
N_ITERS = 250
CANDIDATE_POOL = 120
ROLLOUT_DEPTH = 6
C_PARAM = 10.0
TOTAL_POP = 40000  

class MCTSNode:
    def __init__(self, pop, stops, remaining_steps, candidate_actions):
        self.pop = pop              # population grid at this node (not strictly needed to store for backprop)
        self.stops = stops          # list of stops taken to reach this node
        self.remaining = remaining_steps
        self.children = {}         # action -> child node
        self._untried = list(candidate_actions)  # actions not yet expanded
        self.visits = 0
        self.value = 0.0

    def untried_actions(self):
        return self._untried

    def expand(self, action, child_pop, child_stops, child_remaining, child_candidate_actions):
        # remove from untried and create child node
        try:
            self._untried.remove(action)
        except ValueError:
            pass
        child = MCTSNode(child_pop, child_stops, child_remaining, child_candidate_actions)
        self.children[action] = child
        return child

    def is_fully_expanded(self):
        return len(self._untried) == 0

    def best_child_ucb(self, c_param=1.4):
        best = None
        best_score = -1e9
        for action, child in self.children.items():
            if child.visits == 0:
                score = 1e9 + random.random()  # ensure unvisited children get explored first
            else:
                exploit = child.value / child.visits
                explore = c_param * math.sqrt(math.log(max(1, self.visits)) / child.visits)
                score = exploit + explore
            if score > best_score:
                best_score = score
                best = (action, child)
        return best

def get_candidate_actions_from_pop(pop, stops, num_candidates=100):
    # Heuristic: choose top-pop cells not already in stops.
    # Returns list of (x,y) tuples
    grid = pop.shape[0]
    flat = pop.ravel()
    idxs = np.argsort(flat)[::-1]  # descending by population
    candidates = []
    for idx in idxs:
        x = idx // grid
        y = idx % grid
        if (x,y) in stops:
            continue
        candidates.append((x,y))
        if len(candidates) >= num_candidates:
            break
    return candidates

def rollout_policy(pop, stops, remaining_steps, radius, rollout_depth=6):
    """
    Simple rollout: greedy for one step then random; or purely greedy.
    Returns cumulative reward for rollout.
    """
    total_reward = 0.0
    sim_pop = pop.copy()
    sim_stops = list(stops)
    steps = min(remaining_steps, rollout_depth)
    for t in range(steps):
        # candidate set for rollout (small)
        candidates = get_candidate_actions_from_pop(sim_pop, sim_stops, num_candidates=30)
        if not candidates:
            break
        # Use a greedy immediate reward within these candidates
        best = None
        bestval = -1e9
        for a in candidates:
            val = immediate_reward(sim_pop, sim_stops, a, radius)
            if val > bestval:
                bestval = val
                best = a
        if best is None:
            best = random.choice(candidates)
            bestval = immediate_reward(sim_pop, sim_stops, best, radius)
        sim_stops.append(best)
        total_reward += bestval
        # stochastic transition
        sim_pop = update_population(sim_pop, sim_stops, TOTAL_POP)
    return total_reward

def mcts_select_action(root_pop, root_stops, radius, remaining_steps,
                       iterations=N_ITERS, candidate_pool=CANDIDATE_POOL, 
                       rollout_depth=ROLLOUT_DEPTH, c_param=C_PARAM):
    """
    Run MCTS from the current state and return the selected action (grid coord).
    - root_pop: current population grid
    - root_stops: list of existing stops
    - remaining_steps: how many stops left to place including this one
    - iterations: MCTS iteration budget
    - candidate_pool: number of action candidates considered at root (and subsequently)
    """

    # initial candidate actions: restrict to top-pop cells (faster)
    root_candidates = get_candidate_actions_from_pop(root_pop, root_stops, num_candidates=candidate_pool)
    if not root_candidates:
        # fallback: sample any empty cell
        grid = root_pop.shape[0]
        for x in range(grid):
            for y in range(grid):
                if (x,y) not in root_stops:
                    root_candidates.append((x,y))
                    if len(root_candidates) >= 1:
                        break
            else:
                continue
            break

    root = MCTSNode(root_pop, root_stops, remaining_steps, root_candidates)

    for it in range(iterations):
        node = root
        sim_pop = root_pop.copy()
        sim_stops = list(root_stops)
        # --- Selection & Expansion ---
        # traverse until node with untried actions or terminal
        while True:
            if node.remaining == 0:
                break
            if node.untried_actions():
                # expand one untried action
                action = random.choice(node.untried_actions())
                # simulate applying action
                sim_stops2 = sim_stops + [action]
                reward = immediate_reward(sim_pop, sim_stops2, action, radius)  # immediate reward for choosing action
                # apply stochastic update to pop to produce child pop
                child_pop = update_population(sim_pop, sim_stops2, TOTAL_POP)
                child_remaining = node.remaining - 1
                # create candidate set for child (smaller to keep branching manageable)
                child_candidates = get_candidate_actions_from_pop(child_pop, sim_stops2, num_candidates=max(40, candidate_pool//3))
                child = node.expand(action, child_pop, sim_stops2, child_remaining, child_candidates)
                # run rollout from child
                rollout_reward = rollout_policy(child_pop, sim_stops2, child_remaining, radius, rollout_depth=rollout_depth)
                total_return = reward + rollout_reward
                # backpropagate
                current = child
                while current is not None:
                    current.visits += 1
                    current.value += total_return
                    # we don't have parent pointer — so do explicit traversal from root to update path:
                    # implement a simple backprop by walking from root using the stops sequence?
                    # (simpler approach below: after expansion we will perform backprop using the path tracked)
                    # TODO: keep code simple, we do path tracking above instead (see below).
                    break

                # instead of complicated parent pointers, we rebuild the path and update nodes along it:
                # Path from root to child is the sequence of chosen actions in node.stops beyond root_stops.
                # We'll do a simple backpropagation by walking:
                path_node = root
                path_node.visits += 1
                path_node.value += total_return
                # follow actions in child.stops beyond root_stops
                extra_actions = child.stops[len(root.stops):]
                for a in extra_actions:
                    if a in path_node.children:
                        path_node = path_node.children[a]
                        path_node.visits += 1
                        path_node.value += total_return
                    else:
                        # if missing, stop
                        break
                break  # one expansion per iteration
            else:
                # fully expanded: pick best child by UCB and descend
                pick = node.best_child_ucb(c_param=c_param)
                if pick is None:
                    break
                action, child = pick
                # apply action to sim state
                sim_stops = sim_stops + [action]
                sim_pop = update_population(sim_pop, sim_stops, TOTAL_POP)
                node = child
                continue

    # Choose the best action from root after MCTS: highest avg reward (value / visits)
    best_action = None
    best_score = -1e9
    for action, child in root.children.items():
        if child.visits > 0:
            score = child.value / child.visits
        else:
            score = -1e9
        if score > best_score:
            best_score = score
            best_action = action

    # Fallback if not expanded
    if best_action is None:
        if root._untried:
            best_action = random.choice(root._untried)
        else:
            best_action = random.choice(root_candidates)

    return best_action
