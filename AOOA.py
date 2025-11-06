import time

import numpy as np


def AOOA(pop, fitness_function, lb, ub, max_iter):
    h,  dim = pop.shape[0], pop.shape[1]
    b = 20

    convergence = []
    ct = time.time()
    for _ in range(max_iter):
        fitness = np.array([fitness_function(ind) for ind in pop])
        best_idx = np.argmin(fitness)
        convergence.append(fitness[best_idx])

        # Drone Exchange
        for _ in range(int(0.1 * h * b)):
            hive_a, hive_b = np.random.choice(h, 2, replace=False)
            d1, d2 = np.random.choice(b, 2, replace=False)
            pop[hive_a * b + d1], pop[hive_b * b + d2] = pop[hive_b * b + d2], pop[hive_a * b + d1]

        # Queen Fertilization
        new_pop = pop.copy()
        for i in range(h):
            hive_start = i * b
            hive_end = (i + 1) * b
            queen_idx = hive_start + np.argmin(fitness[hive_start:hive_end])
            best_drones = np.argsort(fitness[hive_start:hive_end])[:max(1, int(0.2 * b))]
            for d in best_drones:
                new_pop[hive_start + d] = pop[queen_idx] + np.random.rand() * (pop[hive_start + d] - pop[queen_idx])
        pop = new_pop

        # Worker Lifecycle
        for i in range(h * b):
            if np.random.rand() < 0.5:
                pop[i] += np.random.uniform(-0.1, 0.1, pop.shape[1])

        # Fading Out
        for i in range(h):
            hive_start = i * b
            hive_end = (i + 1) * b
            worst_idx = np.argsort(fitness[hive_start:hive_end])[-max(1, int(0.1 * b)):]
            pop[hive_start + worst_idx] = np.random.uniform(lb, ub, pop.shape[1])

    best_idx = np.argmin(fitness)
    best_fit = fitness[best_idx]
    best_sol = pop[best_idx]
    ct = time.time() - ct
    return best_fit, convergence, best_sol, ct



