from __future__ import annotations

import random
from typing import List, Sequence, Tuple

from .operators import (bottleneck_move, insertion_mutation, inversion_mutation,
                        swap_mutation)
from .problem import EvalResult, TorsoProblem


def width_local_search(problem: TorsoProblem, perm: Sequence[int], res: EvalResult, t: int,
                       max_evals: int, rng: random.Random, bottleneck_prob: float = 0.5,
                       window: int = 0) -> Tuple[List[int], EvalResult, int]:
    cur = list(perm)
    cur_res = res
    w = cur_res.sm[t]
    spent = 0
    while spent < max_evals and not problem.exhausted() and w > 0:
        r = rng.random()
        if r < bottleneck_prob:
            cand = bottleneck_move(cur, cur_res.deg, t, rng)
        elif r < bottleneck_prob + (1 - bottleneck_prob) * 0.6:
            cand = insertion_mutation(cur, rng, window)
        elif r < bottleneck_prob + (1 - bottleneck_prob) * 0.8:
            cand = swap_mutation(cur, rng)
        else:
            cand = inversion_mutation(cur, rng, max_len=max(2, problem.n // 20))
        cres = problem.evaluate_bounded(cand, t, w)
        spent += 1
        if cres is not None:  # width(cand, t) <= w
            cur, cur_res = cand, cres
            w = cur_res.sm[t]
    return cur, cur_res, problem.repaired(cur_res, t)
