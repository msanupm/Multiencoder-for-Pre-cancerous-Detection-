import time
import numpy as np


def PROPOSED(population, objective_function, lower_bound, upper_bound, max_iter):
    """Botox Optimization Algorithm (BOA) implementation."""
    # Initialize population
    pop_size, dim = population.shape[0], population.shape[1]
    fitness = np.apply_along_axis(objective_function, 1, population)

    # Best solution initialization
    best_idx = np.argmin(fitness)
    best_solution = population[best_idx].copy()
    best_fitness = fitness[best_idx]
    convergence_curve = []
    ct = time.time()
    for t in range(1, max_iter + 1):
        Nb = max(1, dim // t)  # Number of variables selected for Botox injection
        mean_position = np.mean(population, axis=0)

        for i in range(pop_size):
            r = np.min(fitness)/ (np.max(fitness)/fitness[i])   # PROPOSED
            if t < max_iter // 2:
                Botox_amount = mean_position[r] - population[i, r]
            else:
                Botox_amount = best_solution[r] - population[i, r]

            new_solution = population[i].copy()
            new_solution[r] += np.random.rand(Nb) * Botox_amount

            # Apply boundary constraints
            new_solution = np.clip(new_solution, lower_bound, upper_bound)

            new_fitness = objective_function(new_solution)
            if new_fitness < fitness[i]:
                population[i] = new_solution
                fitness[i] = new_fitness

                if new_fitness < best_fitness:
                    best_solution = new_solution.copy()
                    best_fitness = new_fitness

        convergence_curve.append(best_fitness)

    ct = time.time() - ct
    return best_fitness, convergence_curve, best_solution, ct
