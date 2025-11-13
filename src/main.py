import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.ndimage import gaussian_filter
import csv

np.random.seed(1)

GRID = 30  
TOTAL_POP = 40000  
STOPS_TO_PLACE = 8  
COVER_RADIUS = 3

# coeffs for reward calculation
H = 1.0
K = 1.0
ATTRACTION = 0.12
DIFFUSION_SIGMA = 5.0  # std for Gaussian blur
CONGESTION_FACTOR = 0.0  # TODO: implement
NOISE_LEVEL = 0.25  # random noise in pop update

# TODO: evaluation settings, under construction!
# TODO: ask what eval metric to use in project update!
EVALUATION_EPISODES = 2  

OUT_GIF = "res/bus_stop_sim_greedy.gif"
OUT_CSV = "res/bus_stop_sim_results.csv"


def initialize_population(grid, total_pop, center_bias=0.4):
    """
    Initialize a population distribution on a grid with some centers of higher density.
    """
    pop = np.ones((grid, grid), dtype=float)
    centers = [
        (int(grid*0.25), int(grid*0.25)),
        (int(grid*0.75), int(grid*0.7)),
    ]
    for (cx, cy) in centers:
        xs = np.arange(grid) - cx
        ys = np.arange(grid) - cy
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        bump = np.exp(-(X**2 + Y**2)/(2*(grid*0.08)**2))
        pop += center_bias * (bump / bump.sum()) * total_pop * 0.5 / np.prod(pop.shape)
    pop = pop.clip(min=1e-6)
    pop *= total_pop / pop.sum()
    return pop


def coverage_and_people_near(pop, stops, radius):
    """
    Given population grid and stop locations, compute:
    - number of people within radius of any stop
    - fraction of area covered
    - boolean grid of coverage
    """
    grid = pop.shape[0]
    covered = np.zeros_like(pop, dtype=bool)
    for (x,y) in stops:
        xs = np.arange(grid)
        ys = np.arange(grid)
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        dist = np.sqrt((X-x)**2 + (Y-y)**2)
        covered |= (dist <= radius)
    people_near = pop[covered].sum() if covered.any() else 0.0
    area_frac = covered.mean()
    return people_near, area_frac, covered


def immediate_reward(pop, stops, candidate_pos, radius, h=H, k=K):
    """
    Reward function
    """
    stops2 = stops + [candidate_pos]
    people_near, area_frac, _ = coverage_and_people_near(pop, stops2, radius)
    return h * people_near + k * area_frac


def place_greedy(pop, stops, radius):
    """
    Place a stop greedily to maximize immediate reward.
    """
    grid = pop.shape[0]
    best = None
    bestval = -np.inf
    # vectorized-ish scanning with nested loops (grid small)
    for x in range(grid):
        for y in range(grid):
            if (x,y) in stops:
                continue
            val = immediate_reward(pop, stops, (x,y), radius)
            if val > bestval:
                bestval = val
                best = (x,y)
    return best, bestval


def update_population(pop, stops, attraction=ATTRACTION, diffusion_sigma=DIFFUSION_SIGMA, noise_level=NOISE_LEVEL):
    """
    Update population distribution based on current stops.
    """
    grid = pop.shape[0]

    if len(stops) > 0:
        attract_field = np.zeros_like(pop)
        for (x,y) in stops:
            xs = np.arange(grid)
            ys = np.arange(grid)
            X, Y = np.meshgrid(xs, ys, indexing='ij')
            dist2 = (X-x)**2 + (Y-y)**2
            kernel = np.exp(-dist2 / (2*(COVER_RADIUS*0.9)**2))
            attract_field += kernel
        attract_field = attract_field / (attract_field.sum() + 1e-12)

        pop = (1 - attraction) * pop + attraction * attract_field * pop.sum()
        
    pop = gaussian_filter(pop, sigma=diffusion_sigma, mode='reflect')
    noise = np.random.randn(grid, grid) * (pop.mean() * noise_level)
    pop = (pop + noise).clip(min=1e-9)
    pop *= TOTAL_POP / pop.sum()
    return pop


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
        else:
            raise ValueError("Unknown policy: "+str(policy))
        
        stops.append(candidate)
        people_near, area_frac, covered = coverage_and_people_near(pop, stops, radius)
        reward = H * people_near + K * area_frac
        rewards.append(reward)
        covered_history.append(covered.astype(float))
        pop = update_population(pop, stops)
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

results = evaluate_policies(["greedy", "random"], episodes=EVALUATION_EPISODES)

with open(OUT_CSV, "w+", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["policy", "step", "avg_reward", "std_reward"])
    for policy, info in results.items():
        for step, (avg, std) in enumerate(zip(info["avg_rewards"], info["std_rewards"])):
            writer.writerow([policy, step, avg, std])

print(f"Saved results summary to {OUT_CSV}")

single = results["greedy"]["runs"][0]
pop_hist = single["pop_hist"]
stops_seq = single["stops"]
steps = len(stops_seq)

fig, ax = plt.subplots(figsize=(4,4))
im = ax.imshow(pop_hist[0], origin='lower', interpolation='nearest')
title = ax.set_title("Bus stop placement (greedy) - step 0")
ax.set_xticks([])
ax.set_yticks([])

scatter = None 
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

    title.set_text(f"Greedy - step {frame}/{steps}")
    return [im, title]


anim = animation.FuncAnimation(fig, update_frame, frames=steps+1, interval=600, blit=False)
print("Rendering GIF...")
anim.save(OUT_GIF, writer='pillow', fps=1)
print(f"Saved GIF animation to {OUT_GIF}")

# Summary
def summarize_results(results):
    lines = []
    for policy, info in results.items():
        cum = np.sum(info["avg_rewards"])
        lines.append((policy, cum))
    return sorted(lines, key=lambda x: -x[1])

summary = summarize_results(results)
print("Cumulative avg reward (higher is better):")
for policy, cum in summary:
    print(f" - {policy}: {cum:.2f}")

print("\nFiles created:")
print(" - GIF animation (greedy):", OUT_GIF)
print(" - CSV summary:", OUT_CSV)