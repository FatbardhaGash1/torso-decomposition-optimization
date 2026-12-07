import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "experiments"))

from algos import ALGOS  # noqa: E402
from torso.graph_io import load_graph  # noqa: E402
from torso.instances import make_instance  # noqa: E402
from torso.problem import TorsoProblem  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--graph")
    source.add_argument("--instance")
    ap.add_argument("--algo", default="hybrid", choices=list(ALGOS))
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--evaluator", choices=("bits", "sets"), default="bits")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.budget < 1:
        ap.error("--budget must be at least 1")

    graph = load_graph(args.graph) if args.graph else make_instance(args.instance)
    tag = (os.path.splitext(os.path.basename(args.graph))[0]
           if args.graph else args.instance.replace(":", "-"))
    os.makedirs(os.path.join(args.out, "graphs"), exist_ok=True)

    problem = TorsoProblem(graph, budget=args.budget, method=args.evaluator)
    start = time.perf_counter()
    ALGOS[args.algo](problem, random.Random(args.seed))
    elapsed = time.perf_counter() - start
    solutions = problem.archive.solutions()

    print(f"graph n={graph.n} m={graph.m} | algo={args.algo} | evaluator={args.evaluator} | "
          f"evals={problem.evals} | time={elapsed:.2f}s")
    print(f"front size={len(solutions)} | normalised HV={problem.normalised_hv():.5f} | "
          f"reference=({problem.ref[0]:.0f}, {problem.ref[1]:.0f})")

    with open(os.path.join(args.out, f"{tag}_front.json"), "w", encoding="utf-8") as fh:
        json.dump([{"width": w, "t": t, "perm": list(perm)}
                   for w, t, perm in solutions], fh, indent=2)
    with open(os.path.join(args.out, f"{tag}_front.csv"), "w", encoding="utf-8") as fh:
        fh.write("width,t\n")
        for w, t, _ in solutions:
            fh.write(f"{w},{t}\n")
    with open(os.path.join(args.out, f"{tag}_submission.json"), "w", encoding="utf-8") as fh:
        json.dump({"decisionVector": [list(perm) + [t]
                                      for _, t, perm in solutions]}, fh, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.step([t for _, t, _ in solutions], [w for w, _, _ in solutions],
                where="post", marker="o", ms=3)
        ax.set_xlabel("t (torso size = n - t; smaller t is better)")
        ax.set_ylabel("torso width (smaller is better)")
        ax.set_title(f"Pareto front - {args.algo} - {tag}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "graphs", f"{tag}_pareto.png"), dpi=160)
        plt.close(fig)
    except ImportError:
        print("Matplotlib is not installed; Pareto plot skipped.")


if __name__ == "__main__":
    main()
