import numpy as np
from simulation import immediate_reward, update_population

# Hyperparameters for forward search
BEAM_WIDTH = 50  # number of best states to keep at each step
CANDIDATE_POOL = 100  # number of candidate actions to consider from each state
LOOKAHEAD_DEPTH = 3  # how many steps to look ahead when evaluating states
TOTAL_POP = 40000


class ForwardSearchState:
    def __init__(self, pop, stops, remaining_steps, cumulative_reward=0.0):
        self.pop = pop  # current population grid
        self.stops = stops  # list of stops placed so far
        self.remaining_steps = remaining_steps
        self.cumulative_reward = cumulative_reward
        self.value = 0.0  # estimated future value (set during evaluation)

    def __lt__(self, other):
        # For sorting: higher value is better
        return self.value > other.value


def get_candidate_actions(pop, stops, num_candidates=100):
    grid = pop.shape[0]
    flat = pop.ravel()
    idxs = np.argsort(flat)[::-1]  # descending by population
    candidates = []
    
    for idx in idxs:
        x = idx // grid
        y = idx % grid
        if (x, y) in stops:
            continue
        candidates.append((x, y))
        if len(candidates) >= num_candidates:
            break
    
    # Fallback if we couldn't find enough candidates
    if len(candidates) < num_candidates:
        for x in range(grid):
            for y in range(grid):
                if (x, y) not in stops and (x, y) not in candidates:
                    candidates.append((x, y))
                    if len(candidates) >= num_candidates:
                        break
            if len(candidates) >= num_candidates:
                break
    
    return candidates


def evaluate_state_lookahead(state, radius, lookahead_depth=3):
    if state.remaining_steps == 0:
        return state.cumulative_reward
    
    sim_pop = state.pop.copy()
    sim_stops = list(state.stops)
    total_reward = state.cumulative_reward
    
    steps = min(state.remaining_steps, lookahead_depth)
    
    for _ in range(steps):
        # Get candidate actions (smaller pool for efficiency)
        candidates = get_candidate_actions(sim_pop, sim_stops, num_candidates=30)
        if not candidates:
            break
        
        # Greedily select best immediate action
        best_action = None
        best_reward = -np.inf
        
        for action in candidates:
            reward = immediate_reward(sim_pop, sim_stops, action, radius)
            if reward > best_reward:
                best_reward = reward
                best_action = action
        
        if best_action is None:
            break
        
        # Apply the action
        sim_stops.append(best_action)
        total_reward += best_reward
        sim_pop = update_population(sim_pop, sim_stops, TOTAL_POP)
    
    return total_reward


def forward_search_select_action(root_pop, root_stops, radius, remaining_steps,
                                 beam_width=BEAM_WIDTH, 
                                 candidate_pool=CANDIDATE_POOL,
                                 lookahead_depth=LOOKAHEAD_DEPTH):
    """
    Use forward search (beam search) to select the best action.
    
    Args:
        root_pop: current population grid
        root_stops: list of existing stops
        radius: coverage radius for bus stops
        remaining_steps: how many stops left to place (including this one)
        beam_width: number of best states to keep at each search depth
        candidate_pool: number of candidate actions to consider per state
        lookahead_depth: depth of greedy lookahead for state evaluation
    
    Returns:
        best_action: (x, y) coordinate for next bus stop
    """
    
    # Initialize with the root state
    initial_state = ForwardSearchState(root_pop, root_stops, remaining_steps, cumulative_reward=0.0)
    
    # Get candidate actions from root
    candidates = get_candidate_actions(root_pop, root_stops, num_candidates=candidate_pool)
    
    if not candidates:
        # Fallback: return any available cell
        grid = root_pop.shape[0]
        for x in range(grid):
            for y in range(grid):
                if (x, y) not in root_stops:
                    return (x, y)
        return (0, 0)  # ultimate fallback
    
    # Expand root state: create a state for each candidate action
    next_states = []
    
    for action in candidates:
        # Calculate immediate reward for this action
        reward = immediate_reward(root_pop, root_stops, action, radius)
        
        # Apply action to create next state
        new_stops = root_stops + [action]
        new_pop = update_population(root_pop, new_stops, TOTAL_POP)
        new_remaining = remaining_steps - 1
        
        new_state = ForwardSearchState(
            pop=new_pop,
            stops=new_stops,
            remaining_steps=new_remaining,
            cumulative_reward=reward
        )
        
        # Evaluate this state using lookahead
        new_state.value = evaluate_state_lookahead(new_state, radius, lookahead_depth)
        
        next_states.append((action, new_state))
    
    # Sort states by their estimated value
    next_states.sort(key=lambda x: x[1].value, reverse=True)
    
    # Keep only the top beam_width states for beam search
    beam = next_states[:beam_width]
    
    # For deeper search, we could continue expanding the beam for multiple levels
    # But for efficiency and since we only need one action, we pick the best from first level
    if beam:
        best_action, best_state = beam[0]
        return best_action
    
    # Fallback
    return candidates[0]


def forward_search_select_action_deep(root_pop, root_stops, radius, remaining_steps,
                                      beam_width=BEAM_WIDTH,
                                      candidate_pool=CANDIDATE_POOL,
                                      lookahead_depth=LOOKAHEAD_DEPTH,
                                      search_depth=2):
    """
    Deep forward search that expands the beam for multiple levels.
    More computationally expensive but potentially finds better solutions.
    
    Args:
        root_pop: current population grid
        root_stops: list of existing stops
        radius: coverage radius for bus stops
        remaining_steps: how many stops left to place (including this one)
        beam_width: number of best states to keep at each search depth
        candidate_pool: number of candidate actions to consider per state
        lookahead_depth: depth of greedy lookahead for state evaluation
        search_depth: how many levels to expand in beam search
    
    Returns:
        best_action: (x, y) coordinate for next bus stop
    """
    
    # Initialize beam with root state
    initial_state = ForwardSearchState(root_pop, root_stops, remaining_steps, cumulative_reward=0.0)
    beam = [(None, initial_state)]  # (action_from_root, state)
    
    # Expand beam for search_depth levels
    actual_depth = min(search_depth, remaining_steps)
    
    for depth in range(actual_depth):
        next_beam = []
        
        for root_action, state in beam:
            # Get candidates for this state
            candidates = get_candidate_actions(state.pop, state.stops, 
                                              num_candidates=candidate_pool // beam_width if depth > 0 else candidate_pool)
            
            for action in candidates:
                # Calculate immediate reward
                reward = immediate_reward(state.pop, state.stops, action, radius)
                
                # Create next state
                new_stops = state.stops + [action]
                new_pop = update_population(state.pop, new_stops, TOTAL_POP)
                new_remaining = state.remaining - 1
                
                new_state = ForwardSearchState(
                    pop=new_pop,
                    stops=new_stops,
                    remaining_steps=new_remaining,
                    cumulative_reward=state.cumulative_reward + reward
                )
                
                # Evaluate with lookahead
                new_state.value = evaluate_state_lookahead(new_state, radius, lookahead_depth)
                
                # Track the first action taken from root
                first_action = root_action if root_action is not None else action
                next_beam.append((first_action, new_state))
        
        # Sort and keep top beam_width states
        next_beam.sort(key=lambda x: x[1].value, reverse=True)
        beam = next_beam[:beam_width]
        
        if not beam:
            break
    
    # Return the first action of the best trajectory
    if beam:
        best_action, _ = beam[0]
        return best_action
    
    # Fallback to any available position
    candidates = get_candidate_actions(root_pop, root_stops, num_candidates=1)
    return candidates[0] if candidates else (0, 0)