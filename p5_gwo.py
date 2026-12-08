import numpy as np

# Grey Wolf Optimizer for Economic Load Dispatch (3 generating units)
# cost_i(P) = a_i + b_i*P + c_i*P^2
a = np.array([400.0, 400.0, 400.0])
b = np.array([2.0, 2.0, 2.0])
c = np.array([0.005, 0.0075, 0.015])
Pmin = np.array([50.0, 50.0, 30.0])
Pmax = np.array([200.0, 150.0, 100.0])
Pd = 300.0                                   # total power demand (MW)
N_WOLVES, MAX_ITER, DIM = 30, 200, 3

def repair(P):
    # satisfy generator limits and total demand
    for _ in range(50):
        P = np.clip(P, Pmin, Pmax)
        diff = Pd - P.sum()
        if abs(diff) < 1e-9:
            break
        free = (P < Pmax) if diff > 0 else (P > Pmin)
        if not free.any():
            break
        P = P + np.where(free, diff / free.sum(), 0)
    return np.clip(P, Pmin, Pmax)

def fuel_cost(P):
    return np.sum(a + b * P + c * P ** 2)

np.random.seed(5)
wolves = np.array([repair(np.random.uniform(Pmin, Pmax)) for _ in range(N_WOLVES)])

for it in range(MAX_ITER):
    fit = np.array([fuel_cost(w) for w in wolves])
    order = fit.argsort()
    alpha_w, beta_w, delta_w = wolves[order[0]].copy(), wolves[order[1]].copy(), wolves[order[2]].copy()
    a_par = 2 - 2 * it / MAX_ITER            # a decreases from 2 to 0
    for i in range(N_WOLVES):
        new = np.zeros(DIM)
        for leader in (alpha_w, beta_w, delta_w):
            r1, r2 = np.random.rand(DIM), np.random.rand(DIM)
            A, C = 2 * a_par * r1 - a_par, 2 * r2
            new += leader - A * np.abs(C * leader - wolves[i])
        wolves[i] = repair(new / 3)

fit = np.array([fuel_cost(w) for w in wolves])
best = wolves[fit.argmin()]
print("Optimal Power Generation:")
for i, p in enumerate(best, 1):
    print(f"Generator {i}: {p:.2f} MW")
print(f"Total Power: {best.sum():.2f} MW")
print(f"Minimum Fuel Cost: {fuel_cost(best):.2f}")
