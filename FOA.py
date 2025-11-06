import time
import numpy as np


def FOA(X, objective_function, lb, ub, max_iter):
    n_agents, dim = X.shape[0], X.shape[1]
    fitness = np.apply_along_axis(objective_function, 1, X)
    best_idx = np.argmin(fitness)
    best_fossa = X[best_idx]
    best_fitness = fitness[best_idx]

    convergence_curve = []
    ct = time.time()
    for t in range(1, max_iter + 1):
        r1 = np.random.rand(n_agents, dim)  # Random exploration factor
        r2 = np.random.rand(n_agents, dim)  # Random exploitation factor

        # Exploration: Attacking the lemur
        X_new = X + r1 * (best_fossa - r2 * X)
        X_new = np.clip(X_new, lb, ub)

        # Calculate new fitness
        new_fitness = np.apply_along_axis(objective_function, 1, X_new)

        # Exploitation: Chasing the lemur
        X_exploit = X + (1 - 2 * np.random.rand(n_agents, dim)) * ((ub - lb) / t)
        X_exploit = np.clip(X_exploit, lb, ub)

        exploit_fitness = np.apply_along_axis(objective_function, 1, X_exploit)

        # Selection process
        for i in range(n_agents):
            if new_fitness[i] < fitness[i]:
                X[i] = X_new[i]
                fitness[i] = new_fitness[i]
            if exploit_fitness[i] < fitness[i]:
                X[i] = X_exploit[i]
                fitness[i] = exploit_fitness[i]

        # Update best solution
        best_idx = np.argmin(fitness)
        best_fossa = X[best_idx]
        best_fitness = fitness[best_idx]

        convergence_curve.append(best_fitness)
    ct = time.time() - ct
    return best_fitness, convergence_curve, best_fossa, ct
