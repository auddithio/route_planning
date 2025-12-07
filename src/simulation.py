import numpy as np
from scipy.ndimage import gaussian_filter

# Population dynamics parameters
ATTRACTION = 0.12
DIFFUSION_SIGMA = 5.0  # std for Gaussian blur
CONGESTION_FACTOR = 0.0  # TODO: implement
NOISE_LEVEL = 0.25  # random noise in pop update
COVER_RADIUS = 3

# coeffs for reward calculation
H = 1.0
K = 1.0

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


def update_population(pop, stops, total_pop, attraction=ATTRACTION, diffusion_sigma=DIFFUSION_SIGMA, noise_level=NOISE_LEVEL):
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
    pop *= total_pop / pop.sum()
    return pop