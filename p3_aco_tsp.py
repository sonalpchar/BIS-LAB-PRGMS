import numpy as np

# Ant Colony Optimization for TSP - delivery routing between 5 cities
cities = ["Bengaluru", "Mysuru", "Mangaluru", "Hubballi", "Chennai"]
# (longitude, latitude) of each city, distances measured in coordinate units
coords = np.array([[77.6, 13.0], [76.6, 12.3], [74.9, 12.9], [75.1, 15.4], [80.3, 13.1]])
n = len(cities)

dist = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        dist[i][j] = np.linalg.norm(coords[i] - coords[j])

pheromone = np.ones((n, n))
num_ants, max_iter = 5, 100
alpha, beta, rho, Q = 1, 2, 0.5, 100

np.random.seed(7)
best_route, best_dist = None, float('inf')

for _ in range(max_iter):
    routes = []
    for _ant in range(num_ants):
        route = [0]                                   # start at Bengaluru
        visited = {0}
        while len(visited) < n:
            cur = route[-1]
            unvisited = [c for c in range(n) if c not in visited]
            tau = np.array([pheromone[cur][c] ** alpha for c in unvisited])
            eta = np.array([(1 / dist[cur][c]) ** beta for c in unvisited])
            prob = tau * eta
            prob /= prob.sum()
            nxt = np.random.choice(unvisited, p=prob)
            route.append(nxt)
            visited.add(nxt)
        route.append(0)                               # return to Bengaluru
        d = sum(dist[route[k]][route[k + 1]] for k in range(n))
        routes.append((route, d))
        if d < best_dist:
            best_route, best_dist = route, d
    pheromone *= (1 - rho)                            # evaporation
    for route, d in routes:                           # deposit
        for k in range(n):
            pheromone[route[k]][route[k + 1]] += Q / d
            pheromone[route[k + 1]][route[k]] += Q / d

print("Best Delivery Route:")
print(" -> ".join(cities[i] for i in best_route))
print("Shortest Distance:", round(best_dist, 2), "units")
