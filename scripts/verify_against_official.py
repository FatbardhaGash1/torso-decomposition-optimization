#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ast
import importlib.util
import random
import sys
import types
from pathlib import Path

# Make the project's src/ directory importable when this script is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_official_module_without_global_udp(udp_file: Path) -> types.ModuleType:
    source = udp_file.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(udp_file))

    filtered_body = []
    removed_global = False

    for node in tree.body:
        is_udp_assignment = False

        if isinstance(node, ast.Assign):
            is_udp_assignment = any(
                isinstance(target, ast.Name) and target.id == "udp"
                for target in node.targets
            )
        elif isinstance(node, ast.AnnAssign):
            is_udp_assignment = (
                isinstance(node.target, ast.Name) and node.target.id == "udp"
            )

        if is_udp_assignment:
            removed_global = True
            continue

        filtered_body.append(node)

    if not removed_global:
        print(
            "WARNING: Nuk u gjet inicializimi global `udp = ...` në skedarin "
            "zyrtar. Po vazhdoj me importimin normal të pjesës tjetër."
        )

    tree.body = filtered_body
    ast.fix_missing_locations(tree)

    module = types.ModuleType("official_esa_udp_for_verification")
    module.__file__ = str(udp_file.resolve())
    module.__package__ = ""

    code = compile(tree, str(udp_file), "exec")
    exec(code, module.__dict__)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare project evaluator with the official ESA UDP."
    )
    parser.add_argument(
        "--udp-file",
        required=True,
        help="Full path to the .py file containing the official ESA UDP source.",
    )
    parser.add_argument(
        "--graph",
        required=True,
        help="Graph file to test, e.g. data/hard.gr.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=100,
        help="Number of random permutation/t trials (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed (default: 2026).",
    )
    args = parser.parse_args()

    udp_file = Path(args.udp_file).expanduser().resolve()
    graph_file = Path(args.graph).expanduser()
    if not graph_file.is_absolute():
        graph_file = (Path.cwd() / graph_file).resolve()
    else:
        graph_file = graph_file.resolve()

    if not udp_file.is_file():
        print(f"ERROR: Nuk ekziston skedari zyrtar: {udp_file}")
        return 2
    if not graph_file.is_file():
        print(f"ERROR: Nuk ekziston grafi: {graph_file}")
        return 2
    if args.trials <= 0:
        print("ERROR: --trials duhet të jetë numër pozitiv.")
        return 2

    try:
        from torso.graph_io import load_graph
        from torso.evaluator import Evaluator
    except Exception as exc:
        print(f"ERROR: Nuk u importua evaluatori i projektit: {exc}")
        return 2

    try:
        graph = load_graph(str(graph_file))
        evaluator = Evaluator(graph, method="bits")
        module = load_official_module_without_global_udp(udp_file)

        udp_class = getattr(module, "graph_torso_udp", None)
        if udp_class is None:
            raise RuntimeError(
                "Në skedarin zyrtar nuk u gjet klasa `graph_torso_udp`."
            )

        # max_tw=graph.n disables the official UDP's default 500-width cutoff,
        # so both evaluators compare the exact width rather than a capped value.
        official = udp_class(
            str(graph_file),
            max_tw=graph.n,
            max_workers=1,
        )

        official_n = getattr(official, "n_nodes", None)
        if official_n != graph.n:
            raise RuntimeError(
                f"Numri i nyjeve nuk përputhet: projekti n={graph.n}, "
                f"official UDP n={official_n}. Kontrollo nëse është i njëjti graf."
            )

        rng = random.Random(args.seed)
        mismatches = []

        print(
            f"Graph: {graph_file.name} | n={graph.n} | "
            f"trials={args.trials} | evaluator=bits | official max_tw={graph.n}"
        )

        for trial in range(args.trials):
            permutation = list(range(graph.n))
            rng.shuffle(permutation)
            t = rng.randrange(graph.n)

            project_result = evaluator.fitness(permutation, t)
            official_result = official.fitness(permutation + [t])

            project_pair = (int(project_result[0]), int(project_result[1]))
            official_pair = (
                int(official_result[0]),
                int(official_result[1]),
            )

            if project_pair != official_pair:
                mismatches.append(
                    (trial, t, project_pair, official_pair)
                )
                if len(mismatches) >= 10:
                    break

        if mismatches:
            print(f"\nFAILED: u gjetën mospërputhje (duke shfaqur deri 10):")
            for trial, t, project_pair, official_pair in mismatches:
                print(
                    f"  trial={trial}, t={t}: "
                    f"project={project_pair}, official={official_pair}"
                )
            print(
                "\nMos i përdor rezultatet si të verifikuara derisa të "
                "sqarohet shkaku."
            )
            return 1

        print(
            f"\nPASSED: të gjitha {args.trials} rastet përputhen saktësisht "
            "në të dy objektivat (width, t)."
        )
        return 0

    except Exception as exc:
        print(f"\nERROR gjatë verifikimit: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
