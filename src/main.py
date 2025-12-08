import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import csv
import time
import sys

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
TOTAL_POP = 40000  
STOPS_TO_PLACE = 8 
COVER_RADIUS = 3
H = 1.0
K = 1.0 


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
                candidate = ((candidate[0]+1) % grid, candidate[1])

        elif policy == "greedy":
            candidate, _ = place_greedy(pop, stops, radius)
            if candidate in stops:
                candidate = ((candidate[0]+1) % grid, candidate[1])

        elif policy == "mcts":
            remaining = stops_to_place - t
            candidate = mcts_select_action(pop, stops, radius, remaining_steps=remaining)
            if candidate in stops:
                candidate = ((candidate[0]+1) % grid, candidate[1])

        elif policy == "forward":
            remaining = stops_to_place - t
            candidate = forward_search_select_action(pop, stops, radius, remaining_steps=remaining)
            if candidate in stops:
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


def evaluate_policies(policies=["random", "greedy", "mcts", "forward"], episodes=1):
    """
    Evaluate multiple policies over fixed episodes.
    """
    results = {}
    for policy in policies:
        ep_rewards = []
        ep_histories = []

        start_time = time.time()   

        for ep in range(episodes):
            res = run_episode(policy=policy)
            ep_rewards.append(np.array(res["rewards"]))
            ep_histories.append(res)

        elapsed = time.time() - start_time  

        results[policy] = {
            "avg_rewards": np.mean(np.vstack(ep_rewards), axis=0),
            "std_rewards": np.std(np.vstack(ep_rewards), axis=0),
            "runs": ep_histories,
            "runtime_sec": elapsed,                    
            "runtime_per_episode_sec": elapsed / episodes 
        }
    return results


def summarize_results(results):
    lines = []
    for policy, info in results.items():
        cum = np.sum(info["avg_rewards"])
        lines.append((policy, cum))
    return sorted(lines, key=lambda x: -x[1])


scatter = None 

def main():

    policy_arg_options = ["random", "greedy", "mcts", "forward"]
    if len(sys.argv) < 3 or not sys.argv[1].isdigit() or sys.argv[2] not in policy_arg_options:
        print("Usage: python sys/main.py <num_episodes> <policy>")
        print(f"<policy> options: {policy_arg_options}")
        return

    EVALUATION_EPISODES = int(sys.argv[1])
    chosen_policy = sys.argv[2]
    chosen_policy_title = {
        "random": "Random",
        "greedy": "Greedy",
        "mcts": "MCTS",
        "forward": "Forward Search",
    }.get(chosen_policy)

    OUT_GIF = f"res/bus_stop_sim_{chosen_policy}.gif"
    OUT_CSV = f"res/bus_stop_{chosen_policy}.csv"

    results = evaluate_policies([chosen_policy], episodes=EVALUATION_EPISODES)

    with open(OUT_CSV, "w+", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "step", "avg_reward", "std_reward"])
        for policy, info in results.items():
            for step, (avg, std) in enumerate(zip(info["avg_rewards"], info["std_rewards"])):
                writer.writerow([policy, step, avg, std])

    print(f"Saved results summary to {OUT_CSV}")

    for policy, info in results.items():
        total_rt = info["runtime_sec"]
        per_ep_rt = info["runtime_per_episode_sec"]
        print(f"\nRuntime for policy '{policy}':")
        print(f"  Total over {EVALUATION_EPISODES} episodes: {total_rt:.2f} s")
        print(f"  Average per episode: {per_ep_rt:.2f} s")

    single = results[chosen_policy]["runs"][0]
    pop_hist = single["pop_hist"]
    stops_seq = single["stops"]
    steps = len(stops_seq)

    fig, ax = plt.subplots(figsize=(4,4))
    im = ax.imshow(pop_hist[0], origin='lower', interpolation='nearest')
    title = ax.set_title(f"Bus stop placement ({chosen_policy_title}) - step 0")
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

        title.set_text(f"{chosen_policy_title} - step {frame}/{steps}")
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
    print(f" - GIF animation ({chosen_policy_title}):", OUT_GIF)  
    print(" - CSV summary:", OUT_CSV)

if __name__ == "__main__":
    main()
