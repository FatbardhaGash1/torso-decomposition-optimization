from __future__ import annotations

import random
from typing import List, Sequence


def order_crossover(p1: Sequence[int], p2: Sequence[int], rng: random.Random) -> List[int]:
    n = len(p1)
    if n < 2:
        return list(p1)
    a, b = sorted(rng.sample(range(n + 1), 2)) if n > 1 else (0, 0)
    child: List[int] = [-1] * n
    child[a:b] = p1[a:b]
    used = set(p1[a:b])
    pos = b % n
    for k in range(n):
        g = p2[(b + k) % n]
        if g not in used:
            child[pos] = g
            pos = (pos + 1) % n
    return child


def swap_mutation(perm: Sequence[int], rng: random.Random) -> List[int]:
    c = list(perm)
    if len(c) > 1:
        i, j = rng.sample(range(len(c)), 2)
        c[i], c[j] = c[j], c[i]
    return c


def insertion_mutation(perm: Sequence[int], rng: random.Random, window: int = 0) -> List[int]:
    c = list(perm)
    n = len(c)
    if n < 2:
        return c
    i = rng.randrange(n)
    if window > 0:
        j = min(n - 1, max(0, i + rng.randint(-window, window)))
    else:
        j = rng.randrange(n)
    v = c.pop(i)
    c.insert(j, v)
    return c


def inversion_mutation(perm: Sequence[int], rng: random.Random, max_len: int = 0) -> List[int]:
    c = list(perm)
    n = len(c)
    if n < 2:
        return c
    i = rng.randrange(n)
    j = rng.randrange(n)
    if max_len > 0:
        j = min(n - 1, i + rng.randint(1, max_len))
    i, j = min(i, j), max(i, j)
    c[i:j + 1] = c[i:j + 1][::-1]
    return c


def random_mutation(perm: Sequence[int], rng: random.Random) -> List[int]:
    r = rng.random()
    if r < 0.4:
        return insertion_mutation(perm, rng)
    if r < 0.7:
        return swap_mutation(perm, rng)
    return inversion_mutation(perm, rng)


def bottleneck_move(perm: Sequence[int], deg: Sequence[int], t: int, rng: random.Random) -> List[int]:
    n = len(perm)
    sm_t = max(deg[t:]) if t < n else 0
    cands = [i for i in range(t, n) if deg[i] == sm_t]
    i = rng.choice(cands) if cands else rng.randrange(n)
    c = list(perm)
    v = c.pop(i)
    if rng.random() < 0.5:
        j = rng.randint(i, n - 1)
    else:
        j = rng.randint(max(0, i - max(1, n // 10)), i)
    c.insert(j, v)
    return c


def is_permutation(perm: Sequence[int], n: int) -> bool:
    return len(perm) == n and sorted(perm) == list(range(n))
