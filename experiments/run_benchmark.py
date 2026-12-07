"""Benchmark algorithms under the same evaluation budget and random seeds.

Examples:
    python experiments/run_benchmark.py --graph data/easy.gr --budget 100 --seeds 5
    python experiments/run_benchmark.py --graph data/hard.gr --budget 100 --seeds 20 --memory

Outputs (inside --out):
    raw_data/<tag>_runs.csv       one row per (algorithm, seed)
    raw_data/<tag>_trace.csv      anytime curve: evaluations, seconds, hypervolume
    tables/<tag>_summary.csv      descriptive statistics per algorithm
    tables/<tag>_summary.md       Markdown summary
    tables/<tag>_tests.md         paired Wilcoxon tests vs reference algorithm

The primary statistical comparison is paired by seed. The same seed label is
used for each algorithm, although algorithms may consume their RNG streams
differently. P-values are exact two-sided Wilcoxon signed-rank p-values.
Holm correction is applied across the pairwise comparisons within each graph.
"""

import argparse
import csv
import os
import random
import statistics
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from algos import ALGOS  # noqa: E402
from torso.graph_io import load_graph  # noqa: E402
from torso.instances import make_instance  # noqa: E402
from torso.problem import TorsoProblem  # noqa: E402


def write_csv(path, data):
    """Write a list of dictionaries to CSV."""
    if not data:
        raise ValueError(f"No data to write: {path}")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
        writer.writeheader()
        writer.writerows(data)


def holm_adjust(p_values):
    """Return Holm-adjusted p-values in the original input order."""
    count = len(p_values)
    if count == 0:
        return []

    order = sorted(range(count), key=lambda i: p_values[i])
    adjusted = [1.0] * count
    running_max = 0.0

    for rank, index in enumerate(order):
        candidate = (count - rank) * p_values[index]
        running_max = max(running_max, candidate)
        adjusted[index] = min(1.0, running_max)

    return adjusted


def paired_wilcoxon(reference, comparison):
    """Exact two-sided paired Wilcoxon test, with safe handling of ties."""
    from scipy.stats import wilcoxon

    differences = [a - b for a, b in zip(reference, comparison)]
    nonzero = [d for d in differences if d != 0]

    if not nonzero:
        return 0.0, 1.0

    # Pass the paired samples rather than relying on independent-group tests.
    try:
        result = wilcoxon(
            reference,
            comparison,
            zero_method="wilcox",
            alternative="two-sided",
            method="exact",
        )
    except TypeError:
        # Compatibility with older SciPy versions.
        result = wilcoxon(
            reference,
            comparison,
            zero_method="wilcox",
            alternative="two-sided",
            mode="exact",
        )

    return float(result.statistic), float(result.pvalue)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark algorithms with equal evaluation budgets."
    )
    graph_group = parser.add_mutually_exclusive_group(required=True)
    graph_group.add_argument("--graph", help="Path to .gr / edge-list graph")
    graph_group.add_argument(
        "--instance",
        help="Synthetic instance, e.g. cp:300, er:300:4, grid:15x15, ba:300",
    )
    parser.add_argument(
        "--budget", type=int, default=5000,
        help="Permutation evaluations per run (default: 5000)",
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--algos",
        default=",".join(ALGOS),
        help="Comma-separated algorithm names",
    )
    parser.add_argument(
        "--evaluator",
        choices=("bits", "sets"),
        default="bits",
        help="Shared elimination evaluator (default: bits)",
    )
    parser.add_argument(
        "--memory",
        action="store_true",
        help="Measure peak Python memory with tracemalloc (slower)",
    )
    parser.add_argument("--out", default="results")
    parser.add_argument("--instance-seed", type=int, default=0)
    args = parser.parse_args()

    if args.budget < 1 or args.seeds < 1:
        parser.error("--budget and --seeds must be at least 1")

    algo_names = [
        name.strip() for name in args.algos.split(",") if name.strip()
    ]
    unknown = sorted(set(algo_names) - set(ALGOS))
    if not algo_names or unknown:
        parser.error(
            f"Invalid --algos; unknown={unknown}; available={list(ALGOS)}"
        )
    if len(set(algo_names)) != len(algo_names):
        parser.error("--algos contains duplicate algorithm names")

    graph = (
        load_graph(args.graph)
        if args.graph
        else make_instance(args.instance, args.instance_seed)
    )
    tag = (
        os.path.splitext(os.path.basename(args.graph))[0]
        if args.graph
        else args.instance.replace(":", "-")
    )

    for subdir in ("raw_data", "tables", "graphs"):
        os.makedirs(os.path.join(args.out, subdir), exist_ok=True)

    print(
        f"graph: n={graph.n} m={graph.m}  budget={args.budget}  "
        f"seeds={args.seeds}  evaluator={args.evaluator}"
    )

    rows = []
    trace_rows = []

    for name in algo_names:
        algorithm = ALGOS[name]

        for seed in range(args.seeds):
            problem = TorsoProblem(
                graph, budget=args.budget, method=args.evaluator
            )
            rng = random.Random(1000 + seed)

            peak_mb = None
            if args.memory:
                tracemalloc.start()

            start = time.perf_counter()
            try:
                algorithm(problem, rng)
            finally:
                elapsed = time.perf_counter() - start
                if args.memory:
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    peak_mb = round(peak_bytes / (1024 * 1024), 2)
                    tracemalloc.stop()

            evaluations = problem.evals
            budget_ok = evaluations == args.budget

            if evaluations > args.budget:
                raise RuntimeError(
                    f"{name}, seed={seed} exceeded budget: "
                    f"{evaluations}/{args.budget}"
                )

            if len(problem.archive) == 0:
                raise RuntimeError(
                    f"{name}, seed={seed} produced an empty Pareto archive"
                )

            hv_norm = problem.normalised_hv()
            archive = problem.archive

            row = {
                "algo": name,
                "seed": seed,
                "n": graph.n,
                "m": graph.m,
                "budget": args.budget,
                "budget_ok": budget_ok,
                "evaluator": args.evaluator,
                "evals": evaluations,
                "seconds": round(elapsed, 4),
                "hv_norm": round(hv_norm, 6),
                "hv": archive.hypervolume(problem.ref),
                "front_size": len(archive),
                "min_width": min(archive.ws),
                "peak_mb": peak_mb,
            }
            rows.append(row)

            for eval_count, seconds, hv in problem.trace:
                trace_rows.append(
                    {
                        "algo": name,
                        "seed": seed,
                        "evaluator": args.evaluator,
                        "evals": eval_count,
                        "seconds": round(seconds, 4),
                        "hv_norm": hv / (
                            problem.ref[0] * problem.ref[1]
                        ),
                    }
                )

            budget_label = (
                f"{evaluations}/{args.budget}"
                + ("" if budget_ok else " [UNDER BUDGET]")
            )
            print(
                f"  {name:13s} seed={seed} hv={hv_norm:.4f} "
                f"evals={budget_label} front={len(archive):4d} "
                f"time={elapsed:8.2f}s"
            )

    # Raw run-level data and anytime traces.
    write_csv(
        os.path.join(args.out, "raw_data", f"{tag}_runs.csv"), rows
    )
    write_csv(
        os.path.join(args.out, "raw_data", f"{tag}_trace.csv"), trace_rows
    )

    # Descriptive summary.
    summary = []
    for name in algo_names:
        run_rows = [row for row in rows if row["algo"] == name]
        hv_values = [row["hv_norm"] for row in run_rows]
        times = [row["seconds"] for row in run_rows]
        eval_counts = [row["evals"] for row in run_rows]
        memory_values = [
            row["peak_mb"] for row in run_rows
            if row["peak_mb"] is not None
        ]

        summary.append(
            {
                "algo": name,
                "runs": len(run_rows),
                "budget": args.budget,
                "budget_exact_runs": sum(
                    row["budget_ok"] for row in run_rows
                ),
                "evals_min": min(eval_counts),
                "evals_max": max(eval_counts),
                "hv_mean": round(statistics.mean(hv_values), 6),
                "hv_std": round(statistics.pstdev(hv_values), 6),
                "hv_min": min(hv_values),
                "hv_max": max(hv_values),
                "front_mean": round(
                    statistics.mean(row["front_size"] for row in run_rows),
                    1,
                ),
                "time_mean_s": round(statistics.mean(times), 3),
                "peak_mb_mean": (
                    round(statistics.mean(memory_values), 2)
                    if memory_values else None
                ),
            }
        )

    summary_csv = os.path.join(
        args.out, "tables", f"{tag}_summary.csv"
    )
    summary_md = os.path.join(
        args.out, "tables", f"{tag}_summary.md"
    )
    write_csv(summary_csv, summary)

    with open(summary_md, "w", encoding="utf-8") as fh:
        columns = list(summary[0].keys())
        fh.write("| " + " | ".join(columns) + " |\n")
        fh.write("|" + "---|" * len(columns) + "\n")
        for item in summary:
            fh.write(
                "| " + " | ".join(
                    "" if item[column] is None else str(item[column])
                    for column in columns
                ) + " |\n"
            )

    print("\n" + open(summary_md, encoding="utf-8").read())

    # Paired statistical tests. Seed labels are matched across algorithms.
    tests_path = os.path.join(
        args.out, "tables", f"{tag}_tests.md"
    )
    reference_name = (
        "hybrid" if "hybrid" in algo_names else algo_names[-1]
    )

    try:
        # Check that every algorithm has the same seed set.
        seed_maps = {
            name: {
                row["seed"]: row["hv_norm"]
                for row in rows if row["algo"] == name
            }
            for name in algo_names
        }
        reference_seeds = set(seed_maps[reference_name])

        for name in algo_names:
            if set(seed_maps[name]) != reference_seeds:
                raise RuntimeError(
                    f"Seed mismatch between {reference_name} and {name}"
                )

        comparisons = []
        for name in algo_names:
            if name == reference_name:
                continue

            seeds = sorted(reference_seeds)
            reference_values = [
                seed_maps[reference_name][seed] for seed in seeds
            ]
            comparison_values = [
                seed_maps[name][seed] for seed in seeds
            ]
            deltas = [
                a - b
                for a, b in zip(reference_values, comparison_values)
            ]

            statistic, p_value = paired_wilcoxon(
                reference_values, comparison_values
            )

            comparisons.append(
                {
                    "algo": name,
                    "pairs": len(seeds),
                    "wins": sum(delta > 0 for delta in deltas),
                    "ties": sum(delta == 0 for delta in deltas),
                    "losses": sum(delta < 0 for delta in deltas),
                    "median_delta": statistics.median(deltas),
                    "mean_delta": statistics.mean(deltas),
                    "W": statistic,
                    "p_value": p_value,
                }
            )

        adjusted = holm_adjust(
            [item["p_value"] for item in comparisons]
        )
        for item, adjusted_p in zip(comparisons, adjusted):
            item["holm_p"] = adjusted_p

        lines = [
            f"Paired statistical tests for final hypervolume "
            f"({reference_name} vs others)\n",
            "Primary test: paired Wilcoxon signed-rank, exact, two-sided.\n",
            "Pairing is by the same seed label. Algorithms may consume "
            "their RNG streams differently.\n",
            "Holm correction is applied across comparisons within this "
            "graph.\n\n",
            "| algo | pairs | wins | ties | losses | median_delta | "
            "mean_delta | W | p-value | Holm p-value |\n",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
        ]

        for item in comparisons:
            lines.append(
                f"| {item['algo']} | {item['pairs']} | "
                f"{item['wins']} | {item['ties']} | {item['losses']} | "
                f"{item['median_delta']:.6f} | "
                f"{item['mean_delta']:.6f} | {item['W']:.1f} | "
                f"{item['p_value']:.6f} | {item['holm_p']:.6f} |\n"
            )

        lines.extend(
            [
                "\nInterpretation: positive delta means the reference "
                "algorithm has higher hypervolume.\n",
                "A p-value below 0.05 is conventionally considered "
                "statistically significant; interpret it alongside the "
                "number of seeds and effect size.\n",
            ]
        )

        with open(tests_path, "w", encoding="utf-8") as fh:
            fh.writelines(lines)

        print("\n" + "".join(lines))

    except ImportError:
        message = (
            "scipy is not installed: paired Wilcoxon tests were skipped.\n"
        )
        print(message)
        with open(tests_path, "w", encoding="utf-8") as fh:
            fh.write(message)


if __name__ == "__main__":
    main()
