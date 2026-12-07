from __future__ import annotations

from bisect import bisect_right
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Point = Tuple[float, float]


def dominates(a: Point, b: Point) -> bool:
   
    return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])


def filter_nondominated(points: Iterable[Point]) -> List[Point]:

    pts = sorted(set((t, w) for w, t in points))  # by t, then w
    out: List[Point] = []
    best_w = float("inf")
    for t, w in pts:
        if w < best_w:
            out.append((w, t))
            best_w = w
    return out


def hypervolume_2d(points: Iterable[Point], ref: Point) -> float:

    rw, rt = ref
    nd = filter_nondominated(p for p in points if p[0] < rw and p[1] < rt)
    hv = 0.0
    for k, (w, t) in enumerate(nd):
        nxt = nd[k + 1][1] if k + 1 < len(nd) else rt
        hv += (nxt - t) * (rw - w)
    return hv


def fast_nondominated_sort(objs: Sequence[Point]) -> List[List[int]]:

    n = len(objs)
    dominated_by: List[List[int]] = [[] for _ in range(n)]
    count = [0] * n
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(p + 1, n):
            if dominates(objs[p], objs[q]):
                dominated_by[p].append(q)
                count[q] += 1
            elif dominates(objs[q], objs[p]):
                dominated_by[q].append(p)
                count[p] += 1
    for p in range(n):
        if count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt: List[int] = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                count[q] -= 1
                if count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    fronts.pop()
    return fronts


def crowding_distance(objs: Sequence[Point], front: Sequence[int]) -> Dict[int, float]:
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        for i in front:
            dist[i] = float("inf")
        return dist
    for m in (0, 1):
        order = sorted(front, key=lambda i: (objs[i][m], objs[i][1 - m]))
        lo, hi = objs[order[0]][m], objs[order[-1]][m]
        dist[order[0]] = dist[order[-1]] = float("inf")
        if hi == lo:
            continue
        for k in range(1, len(order) - 1):
            dist[order[k]] += (objs[order[k + 1]][m] - objs[order[k - 1]][m]) / (hi - lo)
    return dist


class ParetoArchive:
  
    def __init__(self) -> None:
        self.ts: List[int] = []
        self.ws: List[int] = []
        self.perms: List[Optional[Tuple[int, ...]]] = []

    def __len__(self) -> int:
        return len(self.ts)

    def would_accept(self, w: int, t: int) -> bool:
        idx = bisect_right(self.ts, t) - 1
        return not (idx >= 0 and self.ws[idx] <= w)

    def add(self, w: int, t: int, perm: Tuple[int, ...]) -> bool:
        idx = bisect_right(self.ts, t) - 1
        if idx >= 0 and self.ws[idx] <= w:
            return False  # weakly dominated by an existing point
        if idx >= 0 and self.ts[idx] == t:  # same t, strictly better w -> replace
            self.ws[idx] = w
            self.perms[idx] = perm
            pos = idx
        else:
            pos = idx + 1
            self.ts.insert(pos, t)
            self.ws.insert(pos, w)
            self.perms.insert(pos, perm)
        j = pos + 1
        while j < len(self.ts) and self.ws[j] >= w:  # remove points now dominated
            j += 1
        if j > pos + 1:
            del self.ts[pos + 1:j], self.ws[pos + 1:j], self.perms[pos + 1:j]
        return True

    def points(self) -> List[Point]:
        return list(zip(self.ws, self.ts))

    def solutions(self) -> List[Tuple[int, int, Tuple[int, ...]]]:
        return [(w, t, p) for w, t, p in zip(self.ws, self.ts, self.perms)]

    def hypervolume(self, ref: Point) -> float:
        return hypervolume_2d(self.points(), ref)
