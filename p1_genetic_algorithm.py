import random

# Genetic Algorithm: maximize f(x) = x^2 with 5-bit chromosomes (x in 0..31)
POP_SIZE = 6
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
GENERATIONS = 10
BITS = 5

def fitness(chrom):
    x = int(chrom, 2)
    return x * x

def create_population():
    return [''.join(random.choice('01') for _ in range(BITS)) for _ in range(POP_SIZE)]

def select_parent(pop):
    # tournament selection: best of 2 random individuals
    a, b = random.sample(pop, 2)
    return a if fitness(a) >= fitness(b) else b

def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, BITS - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1, p2

def mutate(chrom):
    bits = list(chrom)
    for i in range(BITS):
        if random.random() < MUTATION_RATE:
            bits[i] = '1' if bits[i] == '0' else '0'
    return ''.join(bits)

random.seed(1)
population = create_population()
best = max(population, key=fitness)

for gen in range(1, GENERATIONS + 1):
    new_pop = [max(population, key=fitness)]          # elitism
    while len(new_pop) < POP_SIZE:
        c1, c2 = crossover(select_parent(population), select_parent(population))
        new_pop.append(mutate(c1))
        if len(new_pop) < POP_SIZE:
            new_pop.append(mutate(c2))
    population = new_pop
    gen_best = max(population, key=fitness)
    if fitness(gen_best) > fitness(best):
        best = gen_best
    print(f"Generation {gen}: Best x = {int(gen_best, 2)}, Fitness = {fitness(gen_best)}")

print("Best Chromosome =", best)
print("Best value of x =", int(best, 2))
print("Maximum fitness =", fitness(best))
