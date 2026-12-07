from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .evaluator import (
    elimination_degrees_bits,
    elimination_degrees_bits_bounded,
    elimination_degrees_sets,
    elimination_degrees_sets_bounded,
    repair_t,
    staircase,
    suffix_max,
)
from .graph_io import Graph
from .pareto import ParetoArchive


@dataclass
class EvalResult:
    deg: List[int]
    sm: List[int]
    stair: List[Tuple[int, int]]  # non-dominated (w, t), t ascending


class TorsoProblem:
    def __init__(self, graph: Graph, budget: Optional[int] = None,
                 ref: Optional[Tuple[float, float]] = None, method: str = "sets",
                 trace_points: int = 50):
        self.graph = graph
        self.n = graph.n
        self.budget = budget
        self.ref = ref if ref is not None else (float(graph.n), float(graph.n))
        self.method = method
        self.archive = ParetoArchive()
        self.evals = 0
        self.t0 = time.perf_counter()
        self.trace: List[Tuple[int, float, float]] = []  # (evals, seconds, hypervolume)
        self._trace_every = max(1, (budget or 10_000) // trace_points)
        self._next_trace = self._trace_every

    # ------------------------------------------------------------------ budget
    def exhausted(self) -> bool:
        return self.budget is not None and self.evals >= self.budget

    def remaining(self) -> int:
        return (self.budget - self.evals) if self.budget is not None else 10 ** 18

    def normalised_hv(self) -> float:
        return self.archive.hypervolume(self.ref) / (self.ref[0] * self.ref[1])

    def _tick(self) -> None:
        self.evals += 1
        if self.evals >= self._next_trace:
            self.trace.append((self.evals, time.perf_counter() - self.t0, self.archive.hypervolume(self.ref)))
            self._next_trace += self._trace_every

    def finish_trace(self) -> None:
        self.trace.append((self.evals, time.perf_counter() - self.t0, self.archive.hypervolume(self.ref)))

    # ------------------------------------------------------------------ evaluation
    def _register(self, perm: Sequence[int], deg: List[int]) -> EvalResult:
        sm = suffix_max(deg)
        stair = staircase(sm)
        frozen: Optional[Tuple[int, ...]] = None
        for w, t in stair:
            if self.archive.would_accept(w, t):
                if frozen is None:
                    frozen = tuple(perm)
                self.archive.add(w, t, frozen)
        return EvalResult(deg, sm, stair)

    def evaluate(self, perm: Sequence[int]) -> EvalResult:
        if self.method == "bits":
            deg = elimination_degrees_bits(self.graph.adj_bits, perm)
        else:
            deg = elimination_degrees_sets(self.graph.adj_sets, perm)
        res = self._register(perm, deg)
        self._tick()
        return res

    def evaluate_bounded(self, perm: Sequence[int], t: int, bound: int) -> Optional[EvalResult]:

        if self.method == "bits":
            deg = elimination_degrees_bits_bounded(self.graph.adj_bits, perm, t, bound)
        else:
            deg = elimination_degrees_sets_bounded(self.graph.adj_sets, perm, t, bound)
        res = self._register(perm, deg) if deg is not None else None
        self._tick()
        return res

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def width_at(res: EvalResult, t: int) -> int:
        return res.sm[t]

    @staticmethod
    def repaired(res: EvalResult, t: int) -> int:
        return repair_t(res.sm, t)
