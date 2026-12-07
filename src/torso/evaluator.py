from __future__ import annotations

from typing import List, Optional, Sequence, Set, Tuple

try:  # Python >= 3.10
    (0).bit_count()

    def popcount(x: int) -> int:
        return x.bit_count()
except AttributeError:  # pragma: no cover
    def popcount(x: int) -> int:
        return bin(x).count("1")


# --------------------------------------------------------------------------- naive
def elimination_degrees_naive(adj_matrix: Sequence[Sequence[int]], perm: Sequence[int]) -> List[int]:
    n = len(perm)
    a = [list(row) for row in adj_matrix]  # copy of the graph
    removed = [False] * n
    deg = []
    for v in perm:
        nbrs = [u for u in range(n) if not removed[u] and u != v and a[v][u]]
        deg.append(len(nbrs))
        for x in nbrs:
            for y in nbrs:
                if x != y:
                    a[x][y] = 1
        removed[v] = True
    return deg


# --------------------------------------------------------------------------- sets
def elimination_degrees_sets(adj_sets: Sequence[Set[int]], perm: Sequence[int]) -> List[int]:
    nb = [set(s) for s in adj_sets]
    deg = [0] * len(perm)
    for i, v in enumerate(perm):
        nv = nb[v]
        deg[i] = len(nv)
        for u in nv:
            s = nb[u]
            s.discard(v)
            s.update(nv)
            s.discard(u)
    return deg


def elimination_degrees_sets_bounded(
    adj_sets: Sequence[Set[int]], perm: Sequence[int], t: int, bound: int
) -> Optional[List[int]]:
    nb = [set(s) for s in adj_sets]
    deg = [0] * len(perm)
    for i, v in enumerate(perm):
        nv = nb[v]
        d = len(nv)
        if i >= t and d > bound:
            return None
        deg[i] = d
        for u in nv:
            s = nb[u]
            s.discard(v)
            s.update(nv)
            s.discard(u)
    return deg


# --------------------------------------------------------------------------- bitsets
def elimination_degrees_bits(adj_bits: Sequence[int], perm: Sequence[int]) -> List[int]:
    nb = list(adj_bits)
    deg = [0] * len(perm)
    for i, v in enumerate(perm):
        nv = nb[v]
        deg[i] = popcount(nv)
        vbit = 1 << v
        m = nv
        while m:
            low = m & -m
            u = low.bit_length() - 1
            nb[u] = (nb[u] | nv) & ~(low | vbit)
            m ^= low
    return deg


def elimination_degrees_bits_bounded(
    adj_bits: Sequence[int], perm: Sequence[int], t: int, bound: int
) -> Optional[List[int]]:
    nb = list(adj_bits)
    n = len(perm)
    deg = [0] * n
    for i, v in enumerate(perm):
        nv = nb[v]
        d = popcount(nv)
        if i >= t and d > bound:
            return None
        deg[i] = d
        vbit = 1 << v
        m = nv
        while m:
            low = m & -m
            u = low.bit_length() - 1
            nb[u] = (nb[u] | nv) & ~(low | vbit)
            m ^= low
    return deg


# --------------------------------------------------------------------------- staircase
def suffix_max(deg: Sequence[int]) -> List[int]:
    n = len(deg)
    sm = [0] * n
    cur = 0
    for i in range(n - 1, -1, -1):
        if deg[i] > cur:
            cur = deg[i]
        sm[i] = cur
    return sm


def staircase(sm: Sequence[int]) -> List[Tuple[int, int]]:

    return [(sm[t], t) for t in range(len(sm)) if t == 0 or sm[t - 1] > sm[t]]


def repair_t(sm: Sequence[int], t: int) -> int:
   
    w = sm[t]
    while t > 0 and sm[t - 1] == w:
        t -= 1
    return t


def width(deg: Sequence[int], t: int) -> int:
    return max(deg[t:])


class Evaluator:

    def __init__(self, graph, method: str = "sets"):
        self.graph = graph
        self.n = graph.n
        if method not in ("bits", "sets", "naive"):
            raise ValueError(method)
        self.method = method
        self._matrix = graph.adjacency_matrix() if method == "naive" else None

    def degrees(self, perm: Sequence[int]) -> List[int]:
        if self.method == "bits":
            return elimination_degrees_bits(self.graph.adj_bits, perm)
        if self.method == "sets":
            return elimination_degrees_sets(self.graph.adj_sets, perm)
        return elimination_degrees_naive(self._matrix, perm)

    def fitness(self, perm: Sequence[int], t: int) -> Tuple[int, int]:
        return width(self.degrees(perm), t), t
