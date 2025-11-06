import time
import numpy as np


def PCOA(trees, obj_func, lb, ub, iter_max):
    pop_size, dim = trees.shape[0], trees.shape[1]
    lb, ub = np.array(lb), np.array(ub)
    best_tree, best_fitness = None, float("inf")
    convergence = []
    ct = time.time()
    for _ in range(iter_max):
        # Evaluate fitness
        fitness = np.apply_along_axis(obj_func, 1, trees)
        best_idx = np.argmin(fitness)
        if fitness[best_idx] < best_fitness:
            best_fitness, best_tree = fitness[best_idx], trees[best_idx].copy()

        convergence.append(best_fitness)

        # Dispersal by gravity (exploitation phase)
        gravity_dispersion = np.random.uniform(-0.1, 0.1, (pop_size, dim)) * (ub - lb)
        cones = trees + gravity_dispersion
        cones = np.clip(cones, lb, ub)

        # Wind pollination (exploration phase)
        wind_idx = np.random.randint(pop_size, size=pop_size)
        pollination_effect = 0.5 * np.random.rand(pop_size, dim) * (trees[wind_idx] - trees)
        trees += pollination_effect
        trees = np.clip(trees, lb, ub)

        # Dispersal by animals (diversification phase)
        levy_factor = np.random.standard_cauchy((pop_size, dim))
        animal_dispersion = levy_factor * (ub - lb) * np.random.rand(pop_size, dim)
        cones = best_tree + animal_dispersion
        cones = np.clip(cones, lb, ub)

        # Update tree positions with best cones found
        new_trees = np.where(np.random.rand(pop_size, 1) < 0.5, trees, cones)

        # Ensure diversity in population
        mutation_mask = np.random.rand(pop_size, dim) < 0.1
        mutation_values = np.random.uniform(lb, ub, (pop_size, dim))
        new_trees = np.where(mutation_mask, mutation_values, new_trees)

        trees = new_trees
    ct = time.time() - ct
    return best_fitness, convergence, best_tree, ct
