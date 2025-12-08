import numpy as np
from simulation import immediate_reward, update_population

# Hyperparameters for forward search
BEAM_WIDTH = 50   # kept for compatibility; not directly used in legacy-style search
CANDIDATE_POOL = 5   # acts like BRANCH_FACTOR from old code
LOOKAHEAD_DEPTH = 4 # like old LOOKAHEAD_DEPTH
TOTAL_POP = 40000


class ForwardSearchState:
    def __init__(self, pop, stops, remaining_steps, cumulative_reward=0.0):
        self.pop = pop  # current population grid
        self.stops = stops  # list of stops placed so far
        self.remaining_steps = remaining_steps
        self.cumulative_reward = cumulative_reward
        self.value = 0.0  # estimated future value (used only in beam-style variants)

    def __lt__(self, other):
        # For sorting: higher value is better
        return self.value > other.value


def get_candidate_actions(pop, stops, radius, num_candidates=100):
    """
    Select candidate actions by immediate reward, like the old forward_search:
    evaluate immediate_reward(pop, stops, (x, y), radius) for all cells and
    keep the top num_candidates.
    """
    grid = pop.shape[0]
    scored = []

    for x in range(grid):
        for y in range(grid):
            if (x, y) in stops:
                continue
            r = immediate_reward(pop, stops, (x, y), radius)
            scored.append(((x, y), r))

    if not scored:
        return []

    # Sort by descending immediate reward
    scored.sort(key=lambda t: t[1], reverse=True)
    return [pos for pos, _ in scored[:num_candidates]]


def evaluate_state_lookahead(state, radius, lookahead_depth=3):
    """
    Greedy rollout from a given state. This is still here for the beam-style
    search if you want to experiment with it, but the main selector now uses
    the recursive forward search below (more faithful to the old code).
    """
    if state.remaining_steps == 0:
        return state.cumulative_reward

    sim_pop = state.pop.copy()
    sim_stops = list(state.stops)
    total_reward = state.cumulative_reward

    steps = min(state.remaining_steps, lookahead_depth)

    for _ in range(steps):
        # Get candidate actions (smaller pool for efficiency), ranked by reward
        candidates = get_candidate_actions(sim_pop, sim_stops, radius, num_candidates=30)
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


def _forward_search_recursive(pop, stops, remaining_stops, depth_limit,
                              branch_factor, radius):
    """
    Legacy-style depth-limited forward search, closely matching your old code:
      - pick top `branch_factor` candidates by immediate reward
      - simulate each, recurse, and accumulate rewards
    Returns: (best_total_reward, best_plan_of_actions)
    """
    # Base case: no more stops to place or depth exhausted
    if remaining_stops == 0 or depth_limit == 0:
        return 0.0, []

    # 1) Evaluate immediate reward for all possible candidate positions,
    #    then keep top `branch_factor`
    candidates = get_candidate_actions(pop, stops, radius, num_candidates=branch_factor)

    if not candidates:
        return 0.0, []

    best_total = -np.inf
    best_plan = []

    for action in candidates:
        # Simulate placing this stop and evolving population
        new_stops = stops + [action]
        reward = immediate_reward(pop, stops, action, radius)
        new_pop = update_population(pop, new_stops, TOTAL_POP)

        future_total, future_plan = _forward_search_recursive(
            new_pop,
            new_stops,
            remaining_stops=remaining_stops - 1,
            depth_limit=depth_limit - 1,
            branch_factor=branch_factor,
            radius=radius,
        )

        total = reward + future_total

        if total > best_total:
            best_total = total
            best_plan = [action] + future_plan

    return best_total, best_plan


def forward_search_select_action(root_pop, root_stops, radius, remaining_steps,
                                 beam_width=BEAM_WIDTH,
                                 candidate_pool=CANDIDATE_POOL,
                                 lookahead_depth=LOOKAHEAD_DEPTH):
    """
    Use a depth-limited forward search (tree search) to select the best action.
    This is now very close to your old forward_search():
      - branch_factor ≈ candidate_pool
      - depth_limit ≈ lookahead_depth
    """
    if remaining_steps <= 0:
        # No stops left to place – fallback: do nothing / arbitrary
        grid = root_pop.shape[0]
        for x in range(grid):
            for y in range(grid):
                if (x, y) not in root_stops:
                    return (x, y)
        return (0, 0)

    depth_limit = min(lookahead_depth, remaining_steps)
    branch_factor = max(1, candidate_pool)  # treat candidate_pool as BRANCH_FACTOR

    best_total, plan = _forward_search_recursive(
        root_pop,
        root_stops,
        remaining_stops=remaining_steps,
        depth_limit=depth_limit,
        branch_factor=branch_factor,
        radius=radius,
    )

    if plan:
        return plan[0]

    # Fallback: if something went wrong, pick any available cell
    grid = root_pop.shape[0]
    for x in range(grid):
        for y in range(grid):
            if (x, y) not in root_stops:
                return (x, y)
    return (0, 0)


def forward_search_select_action_deep(root_pop, root_stops, radius, remaining_steps,
                                      beam_width=BEAM_WIDTH,
                                      candidate_pool=CANDIDATE_POOL,
                                      lookahead_depth=LOOKAHEAD_DEPTH,
                                      search_depth=2):
    """
    Optional: deeper beam-style search. This now also uses reward-based
    candidate selection. You can ignore this if you're mainly interested
    in the legacy-style behavior above.
    """
    # Initialize beam with root state
    initial_state = ForwardSearchState(root_pop, root_stops, remaining_steps, cumulative_reward=0.0)
    beam = [(None, initial_state)]  # (action_from_root, state)

    # Expand beam for search_depth levels
    actual_depth = min(search_depth, remaining_steps)

    for depth in range(actual_depth):
        next_beam = []

        for root_action, state in beam:
            # Allocate candidates per state
            per_state_candidates = max(1, candidate_pool // max(1, beam_width)) if depth > 0 else candidate_pool

            # Get candidates for this state by reward
            candidates = get_candidate_actions(
                state.pop,
                state.stops,
                radius,
                num_candidates=per_state_candidates
            )

            for action in candidates:
                # Calculate immediate reward
                reward = immediate_reward(state.pop, state.stops, action, radius)

                # Create next state
                new_stops = state.stops + [action]
                new_pop = update_population(state.pop, new_stops, TOTAL_POP)
                new_remaining = state.remaining_steps - 1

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
    candidates = get_candidate_actions(root_pop, root_stops, radius, num_candidates=1)
    return candidates[0] if candidates else (0, 0)