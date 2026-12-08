import numpy as np
from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

# PSO for feature selection to improve a classification model
np.random.seed(42)
X, y = make_classification(n_samples=300, n_features=48, n_informative=12,
                           n_redundant=6, random_state=42)
print("Dataset loaded successfully.")
D = X.shape[1]
print("Total Features -", D)

N, MAX_ITER = 15, 30
w, c1, c2 = 0.7, 1.5, 1.5

def select_features(position):
    # sigmoid transfer function -> binary feature mask
    prob = 1 / (1 + np.exp(-position))
    return np.where(prob > 0.5)[0]

def evaluate_classifier(feats):
    if len(feats) == 0:
        return 0.0
    knn = KNeighborsClassifier(n_neighbors=5)
    return cross_val_score(knn, X[:, feats], y, cv=3).mean()

position = np.random.uniform(-4, 4, (N, D))
velocity = np.random.uniform(-1, 1, (N, D))
fitness = np.array([evaluate_classifier(select_features(p)) for p in position])
pbest, pbest_fit = position.copy(), fitness.copy()
g = pbest_fit.argmax()
gbest, gbest_fit = pbest[g].copy(), pbest_fit[g]

for it in range(MAX_ITER):
    for i in range(N):
        r1, r2 = np.random.rand(D), np.random.rand(D)
        velocity[i] = (w * velocity[i] + c1 * r1 * (pbest[i] - position[i])
                       + c2 * r2 * (gbest - position[i]))
        position[i] = np.clip(position[i] + velocity[i], -6, 6)
        fit = evaluate_classifier(select_features(position[i]))
        if fit > pbest_fit[i]:
            pbest[i], pbest_fit[i] = position[i].copy(), fit
        if fit > gbest_fit:
            gbest, gbest_fit = position[i].copy(), fit

best_feats = select_features(gbest)
print("Best selected Features -")
print([int(f) for f in best_feats])
print("Number of selected Features -", len(best_feats))
print("Best Classification Fitness -", round(gbest_fit, 4))
