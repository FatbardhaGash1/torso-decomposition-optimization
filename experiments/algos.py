"""Registry of algorithms compared with the same evaluator and evaluation budget."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from torso.baselines import ga_hv, greedy_heuristic, random_search  # noqa: E402
from torso.nsga2 import NSGA2Config, run_nsga2  # noqa: E402

ALGOS = {
    "random": lambda p, r: random_search(p, r),
    "greedy": lambda p, r: greedy_heuristic(p, r, use_min_fill=True),
    "ga_hv": lambda p, r: ga_hv(p, r),
    "nsga2": lambda p, r: run_nsga2(p, NSGA2Config(), r),
    "nsga2_seeded": lambda p, r: run_nsga2(p, NSGA2Config(seed_fraction=0.2), r),
    "nsga2_ls": lambda p, r: run_nsga2(
        p, NSGA2Config(ls_fraction=0.3, bottleneck_prob=0.3), r
    ),
    "hybrid": lambda p, r: run_nsga2(
        p, NSGA2Config(seed_fraction=0.2, ls_fraction=0.3,
                       bottleneck_prob=0.3), r
    ),
}
