import math
import random


# 1. Objective Function: Minimize Electricity Cost + Discomfort Penalty
def objective_function(nest):
  T, L = nest  # Unpack Temperature (°C) and Lighting (%)
  energy_cost = 0.8 * (32 - T) + 0.05 * L
  comfort_penalty = 2.5 * ((T - 24) ** 2) + 0.01 * ((L - 70) ** 2)
  return energy_cost + comfort_penalty


# Helper Function: Generate step size using Levy Flight
def levy_flight(beta=1.5):
  sigma_u = (
      math.gamma(1 + beta)
      * math.sin(math.pi * beta / 2)
      / (math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2)))
  ) ** (1 / beta)
  u = random.gauss(0, sigma_u)
  v = random.gauss(0, 1)
  return u / (abs(v) ** (1 / beta))


def cuckoo_search():
  random.seed(42)  # Fixed seed for reproducible assignment output

  # 2. Initialize Static Parameters
  N = 10  # Number of nests
  Pa = 0.25  # Discovery probability (25%)
  max_iter = 50  # Maximum iterations

  # 3. Generate N initial nests randomly as (Temperature, Lighting) tuples
  nests = [
      (random.uniform(18.0, 30.0), random.uniform(20.0, 100.0))
      for _ in range(N)
  ]

  # 4. Evaluate fitness of all nests and find the initial best
  fitness = [objective_function(n) for n in nests]
  best_idx = fitness.index(min(fitness))
  best_nest = nests[best_idx]
  best_fitness = fitness[best_idx]

  # 5. Main Optimization Loop
  for iteration in range(1, max_iter + 1):
    # A. Generate a new solution using Levy flight
    i = random.randint(0, N - 1)
    curr_T, curr_L = nests[i]
    best_T, best_L = best_nest

    new_T = curr_T + levy_flight() * 0.1 * (curr_T - best_T)
    new_L = curr_L + levy_flight() * 0.1 * (curr_L - best_L)

    # Clamp values within realistic classroom limits
    new_T = max(18.0, min(30.0, new_T))
    new_L = max(20.0, min(100.0, new_L))
    new_nest = (new_T, new_L)
    new_fitness = objective_function(new_nest)

    # B. Randomly select a host nest and replace if new solution is better
    j = random.randint(0, N - 1)
    if new_fitness < fitness[j]:
      nests[j] = new_nest
      fitness[j] = new_fitness

    # C. Sort & Abandon a fraction (Pa) of poor nests, generate new random ones
    num_abandon = int(Pa * N)
    worst_indices = sorted(range(N), key=lambda k: fitness[k], reverse=True)
    for idx in worst_indices[:num_abandon]:
      nests[idx] = (random.uniform(18.0, 30.0), random.uniform(20.0, 100.0))
      fitness[idx] = objective_function(nests[idx])

    # D. Preserve the global best solution
    curr_best = fitness.index(min(fitness))
    if fitness[curr_best] < best_fitness:
      best_fitness = fitness[curr_best]
      best_nest = nests[curr_best]

  # 6. Display Final Best Solution
  final_T, final_L = best_nest
  print("=== SMART CLASSROOM OPTIMIZATION RESULT ===")
  print(f"Optimal AC Temperature : {final_T:.2f} °C")
  print(f"Optimal Lighting Level : {final_L:.2f} %")
  print(f"Minimum Total Cost     : {best_fitness:.4f}")


if __name__ == "__main__":
  cuckoo_search()
