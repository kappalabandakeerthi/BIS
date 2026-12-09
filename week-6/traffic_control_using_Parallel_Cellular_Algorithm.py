import random
from concurrent.futures import ThreadPoolExecutor

# ==========================================
# TRAFFIC & GRID PARAMETERS
# ==========================================
GRID_ROWS = 4
GRID_COLS = 4
MAX_ITERATIONS = 60

MIN_GREEN = 10.0          # Minimum green light time (seconds)
MAX_GREEN = 60.0          # Maximum green light time (seconds)
YELLOW_ALL_RED_LOST = 12.0 # Total clearance/lost time per full cycle (seconds)
IDEAL_CYCLE_LIMIT = 120.0  # Target maximum cycle duration (seconds)

# Traffic demand: Vehicles arriving per second [North, South, East, West]
# Notice North & South have heavier traffic than East & West
ARRIVAL_RATES = [0.45, 0.40, 0.20, 0.15] 
SATURATION_FLOW = 0.55    # Max vehicles passing per second during green light

MUTATION_RATE = 0.25
STEP_SIZE = 4.0

# ==========================================
# 1. OBJECTIVE FUNCTION: MINIMIZE TRAFFIC DELAY
# ==========================================
def calculate_traffic_delay(timings):
    """
    Calculates total intersection waiting delay (in vehicle-seconds)
    using Webster's simplified delay model + congestion penalties.
    """
    cycle_time = sum(timings) + YELLOW_ALL_RED_LOST
    total_delay = 0.0

    for i in range(4):
        green = timings[i]
        arrival = ARRIVAL_RATES[i]
        red_time = cycle_time - green

        # Uniform delay component (vehicles waiting during red phase)
        uniform_delay = (arrival * (red_time ** 2)) / (2.0 * cycle_time)

        # Capacity check: vehicles arriving in full cycle vs vehicles cleared in green
        vehicles_arriving = arrival * cycle_time
        vehicles_cleared = SATURATION_FLOW * green

        overflow_penalty = 0.0
        if vehicles_arriving > vehicles_cleared:
            # Heavy penalty if green time is too short to clear the queue
            overflow_penalty = (vehicles_arriving - vehicles_cleared) * 25.0

        total_delay += uniform_delay + overflow_penalty

    # Penalty if total cycle time is excessively long
    if cycle_time > IDEAL_CYCLE_LIMIT:
        total_delay += (cycle_time - IDEAL_CYCLE_LIMIT) * 2.0

    return total_delay

def clamp(val, min_v, max_v):
    return max(min_v, min(val, max_v))

# ==========================================
# NEIGHBORHOOD & PARALLEL CELL UPDATE
# ==========================================
def get_neighbors(grid, r, c):
    neighbors = []
    for dr in [-1, 0, 1]:
        for dc in [-1, 0, 1]:
            nr = (r + dr) % GRID_ROWS
            nc = (c + dc) % GRID_COLS
            neighbors.append(grid[nr][nc])
    return neighbors

def update_cell(args):
    grid, i, j = args
    current_cell = grid[i][j]

    # Find best neighbor in 3x3 Moore neighborhood
    neighbors = get_neighbors(grid, i, j)
    local_best = min(neighbors, key=lambda cell: cell["delay"])

    # Move green light timings toward local best neighbor
    new_timings = []
    for lane in range(4):
        r = random.uniform(0, 1)
        val = current_cell["timings"][lane] + r * (local_best["timings"][lane] - current_cell["timings"][lane])
        
        # Mutation for exploration
        if random.uniform(0, 1) < MUTATION_RATE:
            val += random.uniform(-STEP_SIZE, STEP_SIZE)
            
        new_timings.append(clamp(val, MIN_GREEN, MAX_GREEN))

    new_delay = calculate_traffic_delay(new_timings)

    # Greedy Selection
    if new_delay < current_cell["delay"]:
        return {"timings": new_timings, "delay": new_delay}
    else:
        return current_cell

# ==========================================
# MAIN PARALLEL CELLULAR OPTIMIZATION
# ==========================================
def optimize_traffic_signals():
    random.seed(42) # Fixed seed for consistent hard-coded output

    # 2. INITIALIZE POPULATION GRID
    grid = []
    global_best = {"timings": None, "delay": float("inf")}

    for i in range(GRID_ROWS):
        row = []
        for j in range(GRID_COLS):
            timings = [random.uniform(MIN_GREEN, MAX_GREEN) for _ in range(4)]
            delay = calculate_traffic_delay(timings)
            cell = {"timings": timings, "delay": delay}
            row.append(cell)

            if delay < global_best["delay"]:
                global_best = cell
        grid.append(row)

    print(f"Initial Random Best Delay : {global_best['delay']:.2f} sec")
    print(f"Initial Green Timings     : {[round(t, 1) for t in global_best['timings']]}\n")

    # 3. PARALLEL EVOLUTION LOOP
    with ThreadPoolExecutor() as executor:
        for iteration in range(1, MAX_ITERATIONS + 1):
            tasks = [(grid, i, j) for i in range(GRID_ROWS) for j in range(GRID_COLS)]
            results = list(executor.map(update_cell, tasks))

            next_grid = []
            idx = 0
            for i in range(GRID_ROWS):
                row = []
                for j in range(GRID_COLS):
                    updated_cell = results[idx]
                    row.append(updated_cell)
                    if updated_cell["delay"] < global_best["delay"]:
                        global_best = updated_cell
                    idx += 1
                next_grid.append(row)

            grid = next_grid

    # 4. OUTPUT BEST SOLUTION
    return global_best["timings"], global_best["delay"]

if __name__ == "__main__":
    best_timings, min_delay = optimize_traffic_signals()
    directions = ["North", "South", "East", "West"]

    print("=" * 45)
    print("OPTIMIZED TRAFFIC SIGNAL TIMINGS")
    print("=" * 45)
    for d, t in zip(directions, best_timings):
        print(f"{d:<6} Green Light : {t:.2f} seconds")
    print("-" * 45)
    print(f"Total Cycle Time  : {sum(best_timings) + YELLOW_ALL_RED_LOST:.2f} seconds")
    print(f"Minimized Delay   : {min_delay:.2f} vehicle-seconds")
