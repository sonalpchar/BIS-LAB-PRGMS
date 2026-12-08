import random
import numpy as np

# Parallel (Cellular) Algorithm: minimize f(x, y) = x^2 + y^2 on a 6x6 grid
ROWS, COLS, DIM = 6, 6, 2
ITERATIONS = 100
CROSSOVER_RATE, MUTATION_RATE = 0.9, 0.1
LOW, HIGH = -10, 10

def fitness(s):
    return s[0] ** 2 + s[1] ** 2

def neighbours(i, j):
    # Moore neighbourhood (8 surrounding cells, wrap-around grid)
    return [((i + di) % ROWS, (j + dj) % COLS)
            for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]

random.seed(11)
np.random.seed(11)
grid = [[np.random.uniform(LOW, HIGH, DIM) for _ in range(COLS)] for _ in range(ROWS)]

def best_of(g):
    return min((c for row in g for c in row), key=fitness).copy()

global_best = best_of(grid)

for _ in range(ITERATIONS):
    new_grid = [[c.copy() for c in row] for row in grid]       # copy of population
    for i in range(ROWS):
        for j in range(COLS):
            nb = neighbours(i, j)
            p1 = min((grid[a][b] for a, b in nb), key=fitness)  # best neighbour
            a, b = random.choice(nb)
            p2 = grid[a][b]                                     # random neighbour
            if random.random() < CROSSOVER_RATE:
                alpha = random.random()
                child = alpha * p1 + (1 - alpha) * p2           # crossover
            else:
                child = p1.copy()
            if random.random() < MUTATION_RATE:
                child = child + np.random.normal(0, 0.5, DIM)   # mutation
            child = np.clip(child, LOW, HIGH)                   # boundary check
            if fitness(child) < fitness(grid[i][j]):
                new_grid[i][j] = child
    grid = new_grid                                             # simultaneous update
    cand = best_of(grid)
    if fitness(cand) < fitness(global_best):
        global_best = cand

print("Number of cells:", ROWS * COLS)
print("Number of iterations:", ITERATIONS)
print("Best solution found:")
print("x =", global_best[0])
print("y =", global_best[1])
print("Minimum fitness =", fitness(global_best))
