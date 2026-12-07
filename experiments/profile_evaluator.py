"""Phase 5: measure WHERE the time goes and compare evaluator implementations.

    python experiments/profile_evaluator.py --instance cp:300 --reps 20
"""
import argparse
import os
import random
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from torso.evaluator import (elimination_degrees_bits, elimination_degrees_naive,  # noqa: E402
                             elimination_degrees_sets)
from torso.graph_io import load_graph  # noqa: E402
from torso.heuristics import min_degree_order  # noqa: E402
from torso.instances import make_instance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--graph")
    g.add_argument("--instance")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--naive-max-n", type=int, default=250)
    a = ap.parse_args()
    graph = load_graph(a.graph) if a.graph else make_instance(a.instance)
    rng = random.Random(0)
    perms = {"random": [], "min-degree": []}
    for _ in range(a.reps):
        p = list(range(graph.n))
        rng.shuffle(p)
        perms["random"].append(p)
        perms["min-degree"].append(min_degree_order(graph.adj_sets, rng))
    impls = {"bits": lambda p: elimination_degrees_bits(graph.adj_bits, p),
             "sets": lambda p: elimination_degrees_sets(graph.adj_sets, p)}
    if graph.n <= a.naive_max_n:
        mat = graph.adjacency_matrix()
        impls["naive-matrix"] = lambda p: elimination_degrees_naive(mat, p)
    print(f"n={graph.n} m={graph.m}")
    print(f"{'perm type':12s} {'impl':13s} {'ms/eval':>10s} {'peak KB':>10s}")
    for kind, plist in perms.items():
        ref = None
        for name, fn in impls.items():
            tracemalloc.start()
            t0 = time.perf_counter()
            outs = [fn(p) for p in plist]
            dt = (time.perf_counter() - t0) / len(plist) * 1000
            peak = tracemalloc.get_traced_memory()[1] / 1024
            tracemalloc.stop()
            if ref is None:
                ref = outs
            assert outs == ref, "implementations disagree!"
            print(f"{kind:12s} {name:13s} {dt:10.3f} {peak:10.1f}")


if __name__ == "__main__":
    main()
