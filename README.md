# TORSO Decompositions — ESA SpOC 3

A university project for **Design and Analysis of Algorithms** at the Faculty of Electrical and Computer Engineering (FIEK), University of Prishtina.

The project investigates heuristic and evolutionary approaches for the TORSO Decompositions problem from ESA's Spacecraft Operations Competition 3 (SpOC 3). It compares permutation-search algorithms under a shared evaluation budget and a consistent fitness evaluator.

The decision representation consists of a vertex permutation `pi` and a threshold `t`. Both objectives are minimised:

- **Torso width** — the maximum elimination degree among vertices at positions `t` and later.
- **Threshold `t`** — equivalently, maximising the torso size `n - t`.

## Project overview

The implementation uses Python's standard library for its core algorithms. Optional dependencies support plotting and statistical analysis.

- **Core implementation:** Python standard library
- **Optional analysis:** `matplotlib`, `numpy`, `scipy`
- **Problem definition:** [`docs/PROBLEM.md`](docs/PROBLEM.md)
- **Algorithm and complexity analysis:** [`docs/COMPLEXITY.md`](docs/COMPLEXITY.md)

## Core approach

For a fixed vertex permutation, one elimination pass computes the complete elimination-degree sequence:

\[
d_0,d_1,\ldots,d_{n-1}
\]

The torso width for every threshold is obtained by computing suffix maxima:

\[
w(t)=\max_{i\geq t}d_i
\]

Consequently, a single permutation evaluation produces all its candidate threshold-width pairs. The implementation extracts the non-dominated points, forming the permutation's Pareto staircase.

A **threshold-repair** operation replaces a threshold with the smallest threshold that produces the same width. This avoids evaluating redundant threshold choices.

A global Pareto archive maintains the non-dominated solutions discovered throughout the search.

The implementation includes several complementary search strategies:

- Random permutation search
- Greedy min-degree and min-fill heuristics
- A hypervolume-fitness genetic algorithm
- NSGA-II
- NSGA-II with heuristic seeding
- NSGA-II with local search
- A hybrid algorithm combining heuristic initialisation, evolutionary search, and bounded local search

The hybrid approach additionally uses bottleneck-aware mutation to focus the search on vertices contributing to large elimination degrees.

## Repository structure

```text
data/
    easy.gr
    medium.gr
    hard.gr

src/torso/
    graph_io.py
    evaluator.py
    pareto.py
    heuristics.py
    operators.py
    local_search.py
    nsga2.py
    baselines.py

experiments/
    algorithm registry
    benchmark runner
    result plotting
    evaluator profiling

scripts/
    synthetic instance generation
    official UDP cross-check

tests/
    unit tests
    evaluator tests
    algorithm tests
    Pareto archive tests
    graph integration tests

docs/
    PROBLEM.md
    COMPLEXITY.md

main.py
requirements.txt
README.md
```

## Installation

Python 3.10 or newer is recommended.

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the automated test suite:

```powershell
python -m unittest discover -s tests -v
```

## Running the algorithms

### Single run

Run the hybrid algorithm on the medium instance:

```powershell
python main.py --graph data/medium.gr --algo hybrid --budget 2000 --seed 0
```

The bitset evaluator is used by default.

### Repeated benchmark

Compare algorithms using the same graph, evaluator, evaluation budget, and seed configuration:

```powershell
python experiments/run_benchmark.py --graph data/medium.gr --budget 2000 --seeds 5 --evaluator bits
```

### Available algorithms

| Algorithm | Description |
|---|---|
| `random` | Random permutation search |
| `greedy` | Greedy heuristic search |
| `ga_hv` | Hypervolume-fitness genetic algorithm |
| `nsga2` | NSGA-II |
| `nsga2_seeded` | NSGA-II with heuristic seeding |
| `nsga2_ls` | NSGA-II with local search |
| `hybrid` | Hybrid heuristic and evolutionary search |

### Optional evaluator and analysis commands

Run NSGA-II using the set-based evaluator:

```powershell
python main.py --graph data/medium.gr --algo nsga2 --budget 2000 --evaluator sets
```

Generate benchmark plots:

```powershell
python experiments/plot_results.py --tag medium
```

Profile evaluator implementations:

```powershell
python experiments/profile_evaluator.py --graph data/medium.gr --reps 3
```

## Evaluation-budget handling

All algorithms are compared using an explicit fitness-evaluation budget. The budget limits the number of candidate evaluations rather than the number of generations or iterations.

NSGA-II adapts its initial population to the available budget. For example, with a configured population size of 60 and a total budget of 20, the implementation initialises a smaller population of 6 individuals and reserves the remaining evaluations for offspring generation.

For hybrid variants, the local-search phase receives an explicitly reserved portion of the evaluation budget. It cannot exceed its allocated allowance or the global budget.

This prevents initialisation or local search from consuming more evaluations than permitted.

A small budget, such as 20 evaluations, is intended only for smoke testing. It should not be used as sufficient evidence for comparing algorithm quality. Final experiments should use a larger budget and multiple independent seeds.

## Benchmark configuration and results

The final benchmark uses the following configuration:

| Parameter | Configuration |
|---|---|
| Graph instances | Easy, medium, hard |
| Algorithms compared | Random, NSGA-II, hybrid |
| Evaluation budget | 100 per run |
| Independent seeds | 5 |
| Total runs | 45 |
| Evaluator | Bitset (`bits`) |
| Objectives | Torso width and threshold `t` |

Each algorithm receives the same evaluation budget for each graph instance.

### Graph characteristics

| Instance | Vertices (`n`) | Edges (`m`) |
|---|---:|---:|
| Easy | 1,357 | 2,280 |
| Medium | 1,399 | 13,799 |
| Hard | 2,426 | 253,895 |

### Mean hypervolume

The following values are the mean hypervolume scores across five runs for each algorithm. Higher values indicate better coverage relative to the selected reference point.

| Instance | Random | NSGA-II | Hybrid |
|---|---:|---:|---:|
| Easy | 0.955209 | 0.955529 | **0.985020** |
| Medium | 0.625125 | 0.625736 | **0.820838** |
| Hard | 0.633270 | 0.633326 | **0.815818** |

The hybrid algorithm achieved the highest mean hypervolume on all three instances. It also showed lower run-to-run hypervolume variation in these experiments.

These results are descriptive. The paired statistical comparisons, using five seeds and Holm correction, did not reach the conventional 0.05 significance level. Therefore, the observed differences should not be described as statistically significant.

### Generated benchmark plots

The benchmark plotting script generates three visualisations for each graph:

- Convergence plots
- Hypervolume boxplots
- Mean hypervolume with standard-deviation plots

The generated images are stored in:

```text
results/final-benchmark/graphs/
```

The corresponding benchmark tables and raw data are stored in:

```text
results/final-benchmark/tables/
results/final-benchmark/raw_data/
```

## Complexity analysis

Let:

- `n` denote the number of vertices.
- `m` denote the number of edges.
- `B` denote the total fitness-evaluation budget.
- `P` denote the population size.
- `k` denote the Pareto archive size.

The elimination evaluator has a worst-case time complexity of \(O(n^3)\) for the analysed implementations. The actual evaluation cost depends on the elimination degrees of the permutation being evaluated.

The main algorithmic components and their asymptotic bounds are discussed in [`docs/COMPLEXITY.md`](docs/COMPLEXITY.md).

In practice, fitness evaluation dominates the runtime for the tested graph instances. This is also supported by the evaluator profiling experiments.

## Testing and validation

The automated test suite currently contains **28 tests**, all of which pass locally.

The tests cover:

- Agreement between independent evaluator implementations
- Known graph cases and elimination behaviour
- Suffix maxima and Pareto staircase construction
- Pareto archive insertion and dominance handling
- Permutation operators
- Evaluation-budget enforcement
- Algorithm reproducibility
- Local-search evaluation limits
- Integration with the supplied easy, medium, and hard graph instances

### Official ESA UDP validation

The implementation has **not yet been independently validated against the official ESA UDP**.

The project includes:

```text
scripts/verify_against_official.py
```

This script is intended to cross-check the local evaluator against the official implementation. However, the verification has not been completed successfully in the current environment. The adapter function `build_udp()` may also require adjustment to match the actual official UDP constructor.

Consequently, passing the local tests demonstrates internal consistency and correctness against the tested cases, but does not establish full equivalence with the official ESA evaluator.

### Submission format

The exported `*_submission.json` files contain candidate decision vectors. They should be treated as candidate exports, not as confirmed platform-ready submissions.

Before uploading, verify:

- The official submission JSON schema
- The expected objective ordering
- Whether the platform minimises or maximises each objective
- The official hypervolume reference-point convention

The project currently uses `(n, n)` as its hypervolume reference point. Its equivalence to the official platform's convention has not been confirmed.

## Experimental methodology and limitations

For reproducible comparisons:

1. Use the same graph instance for all algorithms.
2. Use the same evaluator implementation.
3. Give every algorithm the same fitness-evaluation budget.
4. Run multiple independent seeds.
5. Report graph dimensions, mean and standard deviation of hypervolume, Pareto-front size, and wall-clock runtime.
6. Distinguish smoke tests from final benchmark experiments.
7. Avoid claims of statistical significance when the sample size and statistical tests do not support them.

The benchmark results are specific to the tested graph instances, evaluator, budget, and random seeds. They should not be interpreted as proof that one algorithm will outperform all alternatives on every TORSO instance.

## Project status

- Core algorithms implemented.
- Bitset and set-based evaluators implemented.
- Pareto archive and staircase extraction implemented.
- Evaluation-budget handling implemented.
- Automated test suite: 28 tests passing.
- Final benchmark: 45 runs completed.
- Benchmark tables and nine visualisations generated.
- Official ESA UDP cross-validation: pending.
- Official platform submission format: pending verification.