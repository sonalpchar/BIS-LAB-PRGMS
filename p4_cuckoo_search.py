import random

# Cuckoo Search for network routing optimization (source A -> destination F)
graph = {
    'A': {'B': 2, 'C': 4},
    'B': {'A': 2, 'C': 1, 'D': 7, 'E': 3},
    'C': {'A': 4, 'B': 1, 'D': 2, 'E': 5},
    'D': {'B': 7, 'C': 2, 'E': 1, 'F': 3},
    'E': {'B': 3, 'C': 5, 'D': 1, 'F': 2},
    'F': {'D': 3, 'E': 2},
}
SOURCE, DEST = 'A', 'F'
NUM_NESTS, PA, MAX_ITER = 5, 0.25, 100

def random_path():
    # random walk from source to destination without revisiting routers
    while True:
        path, node = [SOURCE], SOURCE
        while node != DEST:
            options = [m for m in graph[node] if m not in path]
            if not options:
                break
            node = random.choice(options)
            path.append(node)
        if path[-1] == DEST:
            return path

def cost(path):
    return sum(graph[path[i]][path[i + 1]] for i in range(len(path) - 1))

random.seed(3)
nests = [random_path() for _ in range(NUM_NESTS)]

for _ in range(MAX_ITER):
    cuckoo = random_path()                       # new candidate path
    j = random.randrange(NUM_NESTS)              # random nest
    if cost(cuckoo) < cost(nests[j]):
        nests[j] = cuckoo
    # abandon a fraction (Pa) of the worst nests
    nests.sort(key=cost)
    for k in range(NUM_NESTS - 1, 0, -1):
        if random.random() < PA:
            nests[k] = random_path()

best = min(nests, key=cost)
print("Source Router :", SOURCE)
print("Destination Router :", DEST)
print("Number of Nests :", NUM_NESTS)
print("Abandonment Probability (Pa) :", PA)
print("Maximum Iterations :", MAX_ITER)
print("Optimal Path :", " -> ".join(best))
print("Minimum Routing Cost :", cost(best))
