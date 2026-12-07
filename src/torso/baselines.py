from __future__ import annotations

import random
from typing import List

from .heuristics import min_degree_order, min_fill_order
from .operators import order_crossover, random_mutation
from .pareto import hypervolume_2d
from .problem import TorsoProblem


def random_search(problem: TorsoProblem, rng: random.Random):
    n = problem.n
    while not problem.exhausted():
        perm = list(range(n))
        rng.shuffle(perm)
        problem.evaluate(perm)
    problem.finish_trace()
    return problem.archive


def greedy_heuristic(problem: TorsoProblem, rng: random.Random, use_min_fill: bool = False,
                     min_fill_max_n: int = 600):
    k = 0
    while not problem.exhausted():
        if use_min_fill and problem.n <= min_fill_max_n and k % 10 == 1:
            perm = min_fill_order(problem.graph.adj_sets, rng)
        else:
            perm = min_degree_order(problem.graph.adj_sets, rng)
        problem.evaluate(perm)
        k += 1
    problem.finish_trace()
    return problem.archive


def ga_hv(problem: TorsoProblem, rng: random.Random, pop_size: int = 60, tournament: int = 3,
          crossover_prob: float = 0.9, mutation_prob: float = 0.5, elite: int = 2):
    n = problem.n

    def fit(perm):
        res = problem.evaluate(perm)
        return hypervolume_2d(res.stair, problem.ref)

    pop: List[List[int]] = []
    fits: List[float] = []
    while len(pop) < pop_size and not problem.exhausted():
        p = list(range(n))
        rng.shuffle(p)
        pop.append(p)
        fits.append(fit(p))
    while not problem.exhausted():
        order = sorted(range(len(pop)), key=lambda i: -fits[i])
        new_pop = [pop[i] for i in order[:elite]]
        new_fits = [fits[i] for i in order[:elite]]
        while len(new_pop) < pop_size and not problem.exhausted():
            def pick():
                c = rng.sample(range(len(pop)), min(tournament, len(pop)))
                return pop[max(c, key=lambda i: fits[i])]
            a, b = pick(), pick()
            child = order_crossover(a, b, rng) if rng.random() < crossover_prob else list(a)
            if rng.random() < mutation_prob:
                child = random_mutation(child, rng)
            new_pop.append(child)
            new_fits.append(fit(child))
        pop, fits = new_pop, new_fits
    problem.finish_trace()
    return problem.archive
