import random

# ==========================================
# PARAMETERS & SENSOR DATASET
# ==========================================
POP_SIZE = 40
HEAD_LENGTH = 5
TAIL_LENGTH = HEAD_LENGTH + 1
GENE_LENGTH = HEAD_LENGTH + TAIL_LENGTH

GENERATIONS = 60
MUTATION_RATE = 0.2
CROSSOVER_RATE = 0.75

FUNCTIONS = ['+', '-', '*']
TERMINALS = ['x', '1', '2', '3']

# Solar Sensor Data:
# X = Solar Irradiance (kW/m^2)
# Y = Measured Solar Panel Power Output (kW) -> follows P(x) = 3x^2 + 2x + 1
IRRADIANCE_X = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
POWER_Y      = [2.75, 6.0, 10.75, 17.0, 24.75, 34.0]

# ==========================================
# 1. GENE EXPRESSION (Genotype -> Power Equation)
# ==========================================
def express_gene(chromosome, x_val):
    def eval_node(idx):
        if idx >= len(chromosome):
            return 1.0
        symbol = chromosome[idx]
        if symbol == 'x':
            return float(x_val)
        elif symbol.isdigit():
            return float(symbol)
        else:
            op_count = sum(1 for s in chromosome[:idx] if s in FUNCTIONS)
            left = eval_node(2 * op_count + 1)
            right = eval_node(2 * op_count + 2)
            if symbol == '+': return left + right
            if symbol == '-': return left - right
            if symbol == '*': return left * right
    return eval_node(0)

def gene_to_formula(chromosome):
    def build_str(idx):
        if idx >= len(chromosome):
            return "1"
        symbol = chromosome[idx]
        if symbol not in FUNCTIONS:
            return symbol
        op_count = sum(1 for s in chromosome[:idx] if s in FUNCTIONS)
        left = build_str(2 * op_count + 1)
        right = build_str(2 * op_count + 2)
        return f"({left} {symbol} {right})"
    return build_str(0)

# ==========================================
# 2. FITNESS EVALUATION (Prediction Error - MSE)
# ==========================================
def evaluate_fitness(chromosome):
    error = 0.0
    for x, actual_power in zip(IRRADIANCE_X, POWER_Y):
        predicted_power = express_gene(chromosome, x)
        error += (predicted_power - actual_power) ** 2
    return error / len(IRRADIANCE_X)

# ==========================================
# 3. GENETIC OPERATORS
# ==========================================
def create_chromosome():
    head = [random.choice(FUNCTIONS + TERMINALS) for _ in range(HEAD_LENGTH)]
    tail = [random.choice(TERMINALS) for _ in range(TAIL_LENGTH)]
    return head + tail

def mutate(chromosome):
    mutated = chromosome[:]
    for i in range(GENE_LENGTH):
        if random.random() < MUTATION_RATE:
            mutated[i] = random.choice(FUNCTIONS + TERMINALS) if i < HEAD_LENGTH else random.choice(TERMINALS)
    return mutated

def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        pt = random.randint(1, GENE_LENGTH - 1)
        return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]
    return p1[:], p2[:]

def select_parent(pop, fitnesses):
    candidates = random.sample(range(len(pop)), 3)
    best_idx = min(candidates, key=lambda idx: fitnesses[idx])
    return pop[best_idx]

# ==========================================
# 4. MAIN GEA APPLICATION RUNNER
# ==========================================
def run_solar_gea():
    random.seed(7)  # Fixed seed for reproducible hard-coded results

    # Initialize Population
    population = [create_chromosome() for _ in range(POP_SIZE)]
    fitnesses = [evaluate_fitness(ind) for ind in population]

    best_idx = fitnesses.index(min(fitnesses))
    best_chrom = population[best_idx][:]
    best_error = fitnesses[best_idx]

    # Evolution Generations
    for gen in range(1, GENERATIONS + 1):
        new_pop = [best_chrom[:]]  # Elitism

        while len(new_pop) < POP_SIZE:
            p1 = select_parent(population, fitnesses)
            p2 = select_parent(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            new_pop.append(mutate(c1))
            if len(new_pop) < POP_SIZE:
                new_pop.append(mutate(c2))

        population = new_pop
        fitnesses = [evaluate_fitness(ind) for ind in population]

        curr_best_idx = fitnesses.index(min(fitnesses))
        if fitnesses[curr_best_idx] < best_error:
            best_error = fitnesses[curr_best_idx]
            best_chrom = population[curr_best_idx][:]

        if best_error == 0.0:
            print(f"Optimal Solar Model Discovered at Generation {gen}!")
            break

    # Output Results & Predictions
    print("=" * 55)
    print("SOLAR POWER PREDICTION MODEL (GEA OUTPUT)")
    print("=" * 55)
    print(f"Best Genetic Sequence : {best_chrom}")
    print(f"Discovered Equation   : P(x) = {gene_to_formula(best_chrom)}")
    print(f"Mean Squared Error    : {best_error:.6f} kW^2\n")

    print("Sample Verification (Actual vs Predicted):")
    for x, y in zip(IRRADIANCE_X, POWER_Y):
        pred = express_gene(best_chrom, x)
        print(f"  Irradiance: {x:.1f} kW/m^2 | Actual: {y:5.2f} kW | Predicted: {pred:5.2f} kW")

if __name__ == "__main__":
    run_solar_gea()
