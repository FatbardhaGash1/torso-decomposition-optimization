from __future__ import annotations

import random
from typing import List, Tuple

from .graph_io import Graph


def erdos_renyi(n: int, avg_degree: float, seed: int = 0) -> Graph:
    rng = random.Random(seed)
    p = min(1.0, avg_degree / max(1, n - 1))
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p]
    return Graph.from_edges(n, edges)


def grid(rows: int, cols: int) -> Graph:
    idx = lambda r, c: r * cols + c
    edges: List[Tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                edges.append((idx(r, c), idx(r, c + 1)))
            if r + 1 < rows:
                edges.append((idx(r, c), idx(r + 1, c)))
    return Graph.from_edges(rows * cols, edges)


def barabasi_albert(n: int, k: int = 2, seed: int = 0) -> Graph:
    rng = random.Random(seed)
    k = max(1, min(k, n - 1))
    edges: List[Tuple[int, int]] = []
    for u in range(k + 1):
        for v in range(u + 1, k + 1):
            edges.append((u, v))
    repeated = [x for e in edges for x in e]
    for new in range(k + 1, n):
        chosen = set()
        while len(chosen) < k:
            chosen.add(rng.choice(repeated))
        for c in chosen:
            edges.append((new, c))
            repeated.extend((new, c))
    return Graph.from_edges(n, edges)


def core_periphery(n: int, core_frac: float = 0.25, core_density: float = 0.3, seed: int = 0) -> Graph:
    rng = random.Random(seed)
    n_core = max(2, int(n * core_frac))
    edges: List[Tuple[int, int]] = []
    for u in range(n_core):
        for v in range(u + 1, n_core):
            if rng.random() < core_density:
                edges.append((u, v))
    for v in range(n_core, n):
        edges.append((v, rng.randrange(0, v)))
        if rng.random() < 0.3:
            edges.append((v, rng.randrange(0, v)))
    return Graph.from_edges(n, edges)


def make_instance(spec: str, seed: int = 0) -> Graph:
    parts = spec.split(":")
    kind = parts[0]
    if kind == "er":
        n = int(parts[1])
        deg = float(parts[2]) if len(parts) > 2 else 4.0
        return erdos_renyi(n, deg, seed)
    if kind == "grid":
        r, c = parts[1].split("x")
        return grid(int(r), int(c))
    if kind == "ba":
        return barabasi_albert(int(parts[1]), int(parts[2]) if len(parts) > 2 else 2, seed)
    if kind == "cp":
        return core_periphery(int(parts[1]), seed=seed)
    raise ValueError(f"unknown instance spec: {spec}")
