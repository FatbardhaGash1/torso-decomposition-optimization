from __future__ import annotations

import heapq
import random
from typing import List, Sequence, Set


def min_degree_order(adj_sets: Sequence[Set[int]], rng: random.Random) -> List[int]:
    n = len(adj_sets)
    nb = [set(s) for s in adj_sets]
    heap = [(len(nb[v]), rng.random(), v) for v in range(n)]
    heapq.heapify(heap)
    done = [False] * n
    order: List[int] = []
    while heap:
        d, _, v = heapq.heappop(heap)
        if done[v] or d != len(nb[v]):
            continue
        done[v] = True
        order.append(v)
        nv = nb[v]
        for u in nv:
            s = nb[u]
            s.discard(v)
            s.update(nv)
            s.discard(u)
        for u in nv:
            heapq.heappush(heap, (len(nb[u]), rng.random(), u))
    return order


def min_fill_order(adj_sets: Sequence[Set[int]], rng: random.Random) -> List[int]:
    n = len(adj_sets)
    nb = [set(s) for s in adj_sets]

    def fill(v: int) -> int:
        nv = nb[v]
        return sum(len(nv - nb[u]) - 1 for u in nv) // 2  # nv - nb[u] contains u itself

    stamp = [0] * n
    heap = [(fill(v), len(nb[v]), rng.random(), v, 0) for v in range(n)]
    heapq.heapify(heap)
    done = [False] * n
    order: List[int] = []
    while heap:
        f, d, _, v, st = heapq.heappop(heap)
        if done[v] or st != stamp[v]:
            continue
        done[v] = True
        order.append(v)
        nv = nb[v]
        affected = set(nv)
        for u in nv:
            affected |= nb[u]
        for u in nv:
            s = nb[u]
            s.discard(v)
            s.update(nv)
            s.discard(u)
        affected.discard(v)
        for u in affected:
            if done[u]:
                continue
            stamp[u] += 1
            heapq.heappush(heap, (fill(u), len(nb[u]), rng.random(), u, stamp[u]))
    return order
