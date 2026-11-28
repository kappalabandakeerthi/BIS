import numpy as np

# 1. Define Delivery Stops (X, Y coordinates in km)
stops = {
    "Warehouse": (0, 0),
    "Stop A": (2, 6),
    "Stop B": (8, 5),
    "Stop C": (7, 1),
    "Stop D": (3, 2),
    "Stop E": (5, 8),
}

stop_names = list(stops.keys())
coords = np.array(list(stops.values()))
num_stops = len(stop_names)


# 2. Fitness Function: Convert Wolf's Decimals to a Route & Measure Total Distance
def calculate_route_distance(wolf_position):
    # Sort the decimal values to determine the visit sequence
    route_indices = np.argsort(wolf_position)

    total_distance = 0.0
    for i in range(num_stops):
        current_city = coords[route_indices[i]]
        # Wrap around to the starting stop at the end of the loop
        next_city = coords[route_indices[(i + 1) % num_stops]]
        total_distance += np.linalg.norm(current_city - next_city)

    return total_distance


# 3. Grey Wolf Optimizer (GWO)
def gwo_tsp(num_wolves=25, max_iter=60):
    # Initialize wolves with random decimal values between 0 and 1
    positions = np.random.uniform(0, 1, (num_wolves, num_stops))

    alpha_pos, beta_pos, delta_pos = (
        np.zeros(num_stops),
        np.zeros(num_stops),
        np.zeros(num_stops),
    )
    alpha_score, beta_score, delta_score = (
        float("inf"),
        float("inf"),
        float("inf"),
    )

    for t in range(max_iter):
        # Evaluate each wolf's route distance and update Alpha, Beta, Delta
        for i in range(num_wolves):
            distance = calculate_route_distance(positions[i])

            if distance < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = distance, positions[i].copy()
            elif distance < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = distance, positions[i].copy()
            elif distance < delta_score:
                delta_score, delta_pos = distance, positions[i].copy()

        # Linearly decrease control parameter 'a' from 2 to 0
        a = 2.0 - t * (2.0 / max_iter)

        # Update positions of all wolves toward Alpha, Beta, and Delta
        for i in range(num_wolves):
            for j in range(num_stops):
                r1, r2 = np.random.rand(), np.random.rand()
                A1, C1 = 2 * a * r1 - a, 2 * r2
                X1 = alpha_pos[j] - A1 * abs(C1 * alpha_pos[j] - positions[i, j])

                r1, r2 = np.random.rand(), np.random.rand()
                A2, C2 = 2 * a * r1 - a, 2 * r2
                X2 = beta_pos[j] - A2 * abs(C2 * beta_pos[j] - positions[i, j])

                r1, r2 = np.random.rand(), np.random.rand()
                A3, C3 = 2 * a * r1 - a, 2 * r2
                X3 = delta_pos[j] - A3 * abs(C3 * delta_pos[j] - positions[i, j])

                positions[i, j] = (X1 + X2 + X3) / 3.0

    return alpha_pos, alpha_score


# 4. Run Optimization and Display the Shortest Delivery Route
np.random.seed(10)
best_wolf, min_distance = gwo_tsp(num_wolves=25, max_iter=60)

# Rotate the output list so it always starts and ends at the "Warehouse"
best_indices = list(np.argsort(best_wolf))
warehouse_idx = best_indices.index(0)
ordered_indices = (
    best_indices[warehouse_idx:] + best_indices[:warehouse_idx] + [0]
)
ordered_route = [stop_names[idx] for idx in ordered_indices]

print(f"Shortest Round-Trip Distance: {min_distance:.2f} km\n")
print("Optimal Delivery Sequence:")
print(" -> ".join(ordered_route))
