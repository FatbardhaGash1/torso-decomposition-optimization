from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .heuristics import min_degree_order
from .local_search import width_local_search
from .operators import bottleneck_move, order_crossover, random_mutation
from .pareto import crowding_distance, fast_nondominated_sort
from .problem import EvalResult, TorsoProblem


@dataclass
class NSGA2Config:
    pop_size: int = 60
    crossover_prob: float = 0.9
    mutation_prob: float = 0.5
    bottleneck_prob: float = 0.0
    t_mutation_prob: float = 0.2
    seed_fraction: float = 0.0
    ls_fraction: float = 0.0
    ls_individuals: int = 3
    ls_evals: int = 40

    def __post_init__(self):
        if self.pop_size < 2:
            raise ValueError("pop_size must be at least 2")
        for name in ("crossover_prob", "mutation_prob", "bottleneck_prob",
                     "t_mutation_prob", "seed_fraction", "ls_fraction"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.ls_individuals < 0:
            raise ValueError("ls_individuals cannot be negative")
        if self.ls_evals < 1:
            raise ValueError("ls_evals must be at least 1")


@dataclass
class Individual:
    perm: List[int]
    t: int
    w: int
    res: EvalResult

    @property
    def obj(self) -> Tuple[int, int]:
        return (self.w, self.t)


def _make(problem: TorsoProblem, perm: List[int], t_hint: Optional[int],
          rng: random.Random, resample_t: bool) -> Individual:
    res = problem.evaluate(perm)
    if t_hint is None or resample_t:
        t = rng.choice(res.stair)[1]
    else:
        t = min(max(0, t_hint), problem.n - 1)
    t = problem.repaired(res, t)
    return Individual(perm, t, res.sm[t], res)


def _rank_and_crowd(pop: List[Individual]):
    objs = [ind.obj for ind in pop]
    fronts = fast_nondominated_sort(objs)
    rank: Dict[int, int] = {}
    crowd: Dict[int, float] = {}
    for r, front in enumerate(fronts):
        crowd.update(crowding_distance(objs, front))
        for i in front:
            rank[i] = r
    return fronts, rank, crowd


def _tournament(pop, rank, crowd, rng):
    a, b = rng.randrange(len(pop)), rng.randrange(len(pop))
    if rank[a] != rank[b]:
        return pop[a] if rank[a] < rank[b] else pop[b]
    return pop[a] if crowd[a] >= crowd[b] else pop[b]


def _environmental_selection(pop: List[Individual], candidates: List[Individual],
                             pop_size: int) -> List[Individual]:
    combined = pop + candidates
    if len(combined) <= pop_size:
        return combined
    fronts, _, crowd = _rank_and_crowd(combined)
    selected: List[Individual] = []
    for front in fronts:
        if len(selected) + len(front) <= pop_size:
            selected.extend(combined[i] for i in front)
        else:
            ordered = sorted(front, key=lambda i: -crowd[i])
            selected.extend(combined[i] for i in ordered[:pop_size - len(selected)])
            break
    return selected


def run_nsga2(problem: TorsoProblem, cfg: NSGA2Config, rng: random.Random):
    if problem.budget is None:
        raise ValueError("NSGA-II requires a finite evaluation budget")

    # With a finite budget, use at most one third for initialisation (unless
    # the configured population is smaller). This prevents budget=20 from
    # being consumed entirely by a configured population of 60.
    total_budget = problem.budget
    initial_size = min(cfg.pop_size, max(1, total_budget // 3))
    requested_ls = int(cfg.ls_fraction * total_budget)
    ls_budget = min(requested_ls, max(0, total_budget - initial_size - 1))
    evolution_limit = total_budget - ls_budget

    pop: List[Individual] = []
    n_seed = min(initial_size, int(cfg.seed_fraction * initial_size))
    while len(pop) < initial_size and not problem.exhausted():
        if len(pop) < n_seed:
            perm = min_degree_order(problem.graph.adj_sets, rng)
        else:
            perm = list(range(problem.n))
            rng.shuffle(perm)
        pop.append(_make(problem, perm, None, rng, True))

    if not pop:
        problem.finish_trace()
        return problem.archive

    # Evolutionary phase; the local-search allocation is held back.
    while not problem.exhausted() and problem.evals < evolution_limit:
        fronts, rank, crowd = _rank_and_crowd(pop)
        offspring: List[Individual] = []
        batch_size = min(cfg.pop_size, evolution_limit - problem.evals)
        while len(offspring) < batch_size and not problem.exhausted():
            p1 = _tournament(pop, rank, crowd, rng)
            p2 = _tournament(pop, rank, crowd, rng)
            do_mutation = rng.random() < cfg.mutation_prob
            do_bottleneck = (
                do_mutation and cfg.bottleneck_prob > 0
                and rng.random() < cfg.bottleneck_prob
            )
            # Degree positions belong to p1.perm. Apply the bottleneck move
            # before crossover; do not apply parent degree data to a child.
            base1 = (
                bottleneck_move(p1.perm, p1.res.deg, p1.t, rng)
                if do_bottleneck else list(p1.perm)
            )
            child = (
                order_crossover(base1, p2.perm, rng)
                if rng.random() < cfg.crossover_prob else list(base1)
            )
            if do_mutation and not do_bottleneck:
                child = random_mutation(child, rng)
            t_hint = p1.t if rng.random() < 0.5 else p2.t
            offspring.append(_make(
                problem, child, t_hint, rng,
                rng.random() < cfg.t_mutation_prob,
            ))

        pop = _environmental_selection(pop, offspring, cfg.pop_size)
        if not offspring:
            break

    # Local search is a separate phase with a hard per-phase and global cap.
    ls_spent = 0
    while (ls_spent < ls_budget and not problem.exhausted()
           and cfg.ls_individuals > 0):
        fronts, _, _ = _rank_and_crowd(pop)
        front0 = fronts[0] if fronts else []
        eligible = [pop[i] for i in front0
                    if pop[i].t < problem.n - 1 and pop[i].w > 0]
        if not eligible:
            break
        rng.shuffle(eligible)
        made_progress = False
        for ind in eligible[:cfg.ls_individuals]:
            remaining_ls = ls_budget - ls_spent
            call_budget = min(cfg.ls_evals, remaining_ls, problem.remaining())
            if call_budget <= 0:
                break
            before = problem.evals
            perm, res, t = width_local_search(
                problem, ind.perm, ind.res, ind.t, call_budget, rng
            )
            used = problem.evals - before
            ls_spent += used
            if used:
                made_progress = True
                candidate = Individual(perm, t, res.sm[t], res)
                pop = _environmental_selection(pop, [candidate], cfg.pop_size)
            if ls_spent >= ls_budget or problem.exhausted():
                break
        if not made_progress:
            break

    problem.finish_trace()
    return problem.archive
