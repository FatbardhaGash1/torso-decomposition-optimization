from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Set, Tuple


@dataclass
class Graph:
    n: int
    adj_sets: List[Set[int]]
    adj_bits: List[int] = field(repr=False)
    m: int = 0

    @classmethod
    def from_edges(cls, n: int, edges: Iterable[Tuple[int, int]]) -> "Graph":
        adj: List[Set[int]] = [set() for _ in range(n)]
        for u, v in edges:
            if u == v:
                continue
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"edge ({u},{v}) outside 0..{n - 1}")
            adj[u].add(v)
            adj[v].add(u)
        bits = []
        for a in adj:
            b = 0
            for x in a:
                b |= 1 << x
            bits.append(b)
        m = sum(len(a) for a in adj) // 2
        return cls(n=n, adj_sets=adj, adj_bits=bits, m=m)

    def edges(self) -> List[Tuple[int, int]]:
        return [(u, v) for u in range(self.n) for v in self.adj_sets[u] if u < v]

    def degree_sequence(self) -> List[int]:
        return [len(a) for a in self.adj_sets]

    def adjacency_matrix(self) -> List[List[int]]:
        mat = [[0] * self.n for _ in range(self.n)]
        for u in range(self.n):
            for v in self.adj_sets[u]:
                mat[u][v] = 1
        return mat


def load_graph(path: str, one_indexed: Optional[bool] = None) -> Graph:
    declared_n: Optional[int] = None
    has_header = False
    raw: List[Tuple[int, int]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line[0] in "c#%":
                continue
            tok = line.split()
            if tok[0] == "p":
                has_header = True
                declared_n = int(tok[2])
                continue
            if tok[0] == "e":
                tok = tok[1:]
            if len(tok) < 2:
                continue
            raw.append((int(tok[0]), int(tok[1])))
    if not raw and declared_n is None:
        raise ValueError(f"no graph data found in {path}")
    lo = min(min(u, v) for u, v in raw) if raw else 0
    hi = max(max(u, v) for u, v in raw) if raw else -1
    if one_indexed is None:
        one_indexed = True if has_header else (lo >= 1)
    shift = 1 if one_indexed else 0
    n = declared_n if declared_n is not None else (hi - shift + 1)
    n = max(n, hi - shift + 1)
    return Graph.from_edges(n, [(u - shift, v - shift) for u, v in raw])


def save_graph_gr(graph: Graph, path: str, comment: str = "") -> None:
    """Write PACE .gr format (1-indexed)."""
    with open(path, "w", encoding="utf-8") as fh:
        if comment:
            fh.write(f"c {comment}\n")
        fh.write(f"p tw {graph.n} {graph.m}\n")
        for u, v in graph.edges():
            fh.write(f"{u + 1} {v + 1}\n")
