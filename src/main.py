import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import csv

from simulation import (
    initialize_population,
    coverage_and_people_near,
    immediate_reward,
    place_greedy,
    update_population
)

from mcts import mcts_select_action
from forward import forward_search_select_action

np.random.seed(1)

# grid and simulation parameters
GRID = 30  
TOTAL_POP = 40000  # redudant TODO
STOPS_TO_PLACE = 8 
COVER_RADIUS = 3
H = 1.0
K = 1.0 

# TODO: evaluation settings, under construction!
# TODO: ask what eval metric to use in project update!
EVALUATION_EPISODES = 2  

OUT_GIF = "res/bus_stop_sim_forward.gif"
OUT_CSV = "res/bus_stop_forward.csv"


# TODO: Decide policy to use - Q-learning, SARSA, MCTS
# TODO: decide what to put in extension in project update
def run_episode(policy="greedy", grid=GRID, total_pop=TOTAL_POP, stops_to_place=STOPS_TO_PLACE, radius=COVER_RADIUS):
    pop = initialize_population(grid, total_pop)
    stops = []
    rewards = []
    covered_history = []
    pop_hist = [pop.copy()]

    for t in range(stops_to_place):
        if policy == "random":
            candidate = (np.random.randint(0, grid), np.random.randint(0, grid))
            if candidate in stops:
                # fallback
                candidate = ((candidate[0]+1) % grid, candidate[1])
        elif policy == "greedy":
            candidate, _ = place_greedy(pop, stops, radius)
            if candidate in stops:
                candidate = ((candidate[0]+1) % grid, candidate[1])

        elif policy == "mcts":
            remaining = stops_to_place - t  # if t is 0-index count
            candidate = mcts_select_action(pop, stops, radius, remaining_steps=remaining)
            if candidate in stops:
                # a safety fallback
                candidate = ((candidate[0]+1) % grid, candidate[1])

        elif policy == "forward":
            remaining = stops_to_place - t
            candidate = forward_search_select_action(pop, stops, radius, remaining_steps=remaining)
            if candidate in stops:
                # a safety fallback
                candidate = ((candidate[0]+1) % grid, candidate[1])

        else:
            raise ValueError("Unknown policy: "+str(policy))
        
        stops.append(candidate)
        people_near, area_frac, covered = coverage_and_people_near(pop, stops, radius)
        reward = H * people_near + K * area_frac
        rewards.append(reward)
        covered_history.append(covered.astype(float))
        pop = update_population(pop, stops, TOTAL_POP)
        pop_hist.append(pop.copy())

    return {
        "pop_hist": pop_hist,
        "stops": stops,
        "rewards": rewards,
        "covered_history": covered_history
    }

def evaluate_policies(policies=["greedy", "random"], episodes=EVALUATION_EPISODES):
    """
    Evaluate multiple policies over fixed episodes.
    TODO: is this what we want?
    """
    results = {}
    for policy in policies:
        ep_rewards = []
        ep_histories = []
        for ep in range(episodes):
            res = run_episode(policy=policy)
            ep_rewards.append(np.array(res["rewards"]))
            ep_histories.append(res)
        results[policy] = {
            "avg_rewards": np.mean(np.vstack(ep_rewards), axis=0),
            "std_rewards": np.std(np.vstack(ep_rewards), axis=0),
            "runs": ep_histories
        }
    return results

# Summary
def summarize_results(results):
    lines = []
    for policy, info in results.items():
        cum = np.sum(info["avg_rewards"])
        lines.append((policy, cum))
    return sorted(lines, key=lambda x: -x[1])

scatter = None 

def main():
    results = evaluate_policies(["forward"], episodes=EVALUATION_EPISODES)

    with open(OUT_CSV, "w+", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "step", "avg_reward", "std_reward"])
        for policy, info in results.items():
            for step, (avg, std) in enumerate(zip(info["avg_rewards"], info["std_rewards"])):
                writer.writerow([policy, step, avg, std])

    print(f"Saved results summary to {OUT_CSV}")

    single = results["forward"]["runs"][0]
    pop_hist = single["pop_hist"]
    stops_seq = single["stops"]
    steps = len(stops_seq)

    fig, ax = plt.subplots(figsize=(4,4))
    im = ax.imshow(pop_hist[0], origin='lower', interpolation='nearest')
    title = ax.set_title("Bus stop placement (Forward Search) - step 0")
    ax.set_xticks([])
    ax.set_yticks([])

    def update_frame(frame):
        global scatter
        if frame == 0:
            data = pop_hist[0]
            current_stops = []
        else:
            data = pop_hist[frame]
            current_stops = stops_seq[:frame]

        im.set_data(data)

        if scatter:
            scatter.remove()

        scatter = None
        if len(current_stops) > 0:
            xs = [p[1] for p in current_stops]
            ys = [p[0] for p in current_stops]
            scatter = ax.scatter(xs, ys, s=80, c='yellow', edgecolor='black', linewidths=0.6, marker='s')

        title.set_text(f"Forward Search - step {frame}/{steps}")
        return [im, title]


    anim = animation.FuncAnimation(fig, update_frame, frames=steps+1, interval=600, blit=False)
    print("Rendering GIF...")
    anim.save(OUT_GIF, writer='pillow', fps=1)
    print(f"Saved GIF animation to {OUT_GIF}")

    summary = summarize_results(results)
    print("Cumulative avg reward (higher is better):")
    for policy, cum in summary:
        print(f" - {policy}: {cum:.2f}")

    print("\nFiles created:")
    print(" - GIF animation (greedy):", OUT_GIF)
    print(" - CSV summary:", OUT_CSV)

if __name__ == "__main__":
    main()