import random

# Gene Expression Algorithm (Gene Expression Programming)
# Goal: discover the formula behind data points of y = x^2 + 2x + 1
FUNCS = ['+', '-', '*']
TERMS = ['x', '1', '2']
HEAD, GENES = 4, 2
TAIL = HEAD + 1                        # tail = h + (max arity - 1) = h + 1
POP_SIZE, MAX_GEN = 50, 100
MUT_RATE, CX_RATE = 0.1, 0.7
data = [(x, x * x + 2 * x + 1) for x in range(-5, 6)]

def random_gene():
    head = [random.choice(FUNCS + TERMS) for _ in range(HEAD)]
    tail = [random.choice(TERMS) for _ in range(TAIL)]       # tail: terminals only
    return head + tail

def random_chromosome():
    return [random_gene() for _ in range(GENES)]

def express_gene(gene, x):
    # read gene left to right to build the expression tree (Karva notation)
    nodes = [[s, []] for s in gene]
    queue, idx = [nodes[0]], 1
    for node in queue:
        if node[0] in FUNCS:
            for _ in range(2):
                node[1].append(nodes[idx]); queue.append(nodes[idx]); idx += 1
    def ev(n):
        s, ch = n
        if s == 'x': return x
        if s == '1': return 1
        if s == '2': return 2
        l, r = ev(ch[0]), ev(ch[1])
        return l + r if s == '+' else l - r if s == '-' else l * r
    return ev(nodes[0])

def to_string(gene):
    nodes = [[s, []] for s in gene]
    queue, idx = [nodes[0]], 1
    for node in queue:
        if node[0] in FUNCS:
            for _ in range(2):
                node[1].append(nodes[idx]); queue.append(nodes[idx]); idx += 1
    def st(n):
        return n[0] if not n[1] else f"({st(n[1][0])}{n[0]}{st(n[1][1])})"
    return st(nodes[0])

def express(chrom, x):
    return sum(express_gene(g, x) for g in chrom)            # genes joined with '+'

def error(chrom):
    return sum(abs(express(chrom, x) - y) for x, y in data)

def select(pop, errs):
    cand = random.sample(range(len(pop)), 3)                 # pick 3, choose best
    return pop[min(cand, key=lambda i: errs[i])]

def crossover(p1, p2):
    c1 = [g[:] for g in p1]; c2 = [g[:] for g in p2]
    if random.random() < CX_RATE:
        gi = random.randrange(GENES)
        cut = random.randint(1, HEAD + TAIL - 1)
        c1[gi][cut:], c2[gi][cut:] = p2[gi][cut:], p1[gi][cut:]
    return c1, c2

def mutate(chrom):
    for g in chrom:
        for k in range(len(g)):
            if random.random() < MUT_RATE:
                g[k] = random.choice(FUNCS + TERMS) if k < HEAD else random.choice(TERMS)
    return chrom

random.seed(2)
population = [random_chromosome() for _ in range(POP_SIZE)]
best, best_err = None, float('inf')

print("Target Formula: y = x^2 + 2x + 1")
for gen in range(MAX_GEN):
    errs = [error(c) for c in population]
    i = min(range(POP_SIZE), key=lambda k: errs[k])
    if errs[i] < best_err:
        best, best_err = [g[:] for g in population[i]], errs[i]
        print(f"Gen {gen} | Best Error: {best_err}")
    if best_err == 0:
        break
    new_pop = [[g[:] for g in best]]                         # keep single best
    while len(new_pop) < POP_SIZE:
        c1, c2 = crossover(select(population, errs), select(population, errs))
        new_pop.append(mutate(c1))
        if len(new_pop) < POP_SIZE:
            new_pop.append(mutate(c2))
    population = new_pop

print("Winning Genes:", [''.join(g) for g in best])
print("Final Formula:", ' + '.join(to_string(g) for g in best))
print("Error:", best_err)
