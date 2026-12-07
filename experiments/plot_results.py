"""Generate final benchmark figures from benchmark CSV files."""
import argparse
import csv
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing benchmark file: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def plot_convergence(rows, output):
    trace = defaultdict(lambda: defaultdict(list))

    for row in rows:
        trace[row["algo"]][int(row["evals"])].append(float(row["hv_norm"]))

    plt.figure(figsize=(8, 5))

    for algo in sorted(trace):
        evaluations = sorted(trace[algo])
        means = [
            sum(trace[algo][x]) / len(trace[algo][x])
            for x in evaluations
        ]
        plt.plot(evaluations, means, marker="o", markersize=3, label=algo)

    plt.xlabel("Fitness evaluations")
    plt.ylabel("Normalised hypervolume")
    plt.title("Convergence comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def plot_boxplot(rows, output):
    values = defaultdict(list)

    for row in rows:
        values[row["algo"]].append(float(row["hv_norm"]))

    algorithms = sorted(values)

    plt.figure(figsize=(8, 5))
    try:
        plt.boxplot(
            [values[a] for a in algorithms],
            tick_labels=algorithms
        )
    except TypeError:
        plt.boxplot(
            [values[a] for a in algorithms],
            labels=algorithms
        )

    plt.ylabel("Final normalised hypervolume")
    plt.title("Final hypervolume distribution across seeds")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def plot_summary(rows, output):
    algorithms = [row["algo"] for row in rows]
    means = [float(row["hv_mean"]) for row in rows]
    deviations = [float(row["hv_std"]) for row in rows]

    plt.figure(figsize=(8, 5))
    plt.bar(
        algorithms,
        means,
        yerr=deviations,
        capsize=6
    )
    plt.ylabel("Mean normalised hypervolume")
    plt.title("Mean hypervolume with standard deviation")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--results", default="results/final-benchmark")
    args = parser.parse_args()

    root = Path(args.results)
    raw = root / "raw_data"
    tables = root / "tables"
    graphs = root / "graphs"
    graphs.mkdir(parents=True, exist_ok=True)

    trace_rows = read_csv(raw / f"{args.tag}_trace.csv")
    run_rows = read_csv(raw / f"{args.tag}_runs.csv")
    summary_rows = read_csv(tables / f"{args.tag}_summary.csv")

    if not trace_rows or not run_rows or not summary_rows:
        raise ValueError(f"Empty benchmark data for graph: {args.tag}")

    plot_convergence(
        trace_rows,
        graphs / f"{args.tag}_convergence.png"
    )
    plot_boxplot(
        run_rows,
        graphs / f"{args.tag}_boxplot.png"
    )
    plot_summary(
        summary_rows,
        graphs / f"{args.tag}_summary.png"
    )

    print(f"Generated figures for {args.tag}:")
    for suffix in ("convergence", "boxplot", "summary"):
        path = graphs / f"{args.tag}_{suffix}.png"
        print(f"  {path}")


if __name__ == "__main__":
    main()
