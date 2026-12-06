# Algorithm design and complexity analysis

Notation: n = |V|, m = |E|, d_i = out-degree of the i-th eliminated vertex in the elimination
game, Delta_pi = max_i d_i, E+ = edges of the filled graph (so sum_i d_i = |E+|),
P = population size, B = evaluation budget (G = B/P generations), k = archive size (k <= n).

## 1. Structural lemmas (the basis of the algorithm)

**Lemma 1 (monotone width).** w(t) = max_{i>=t} d_i is non-increasing in t.
*Proof.* The set {i >= t+1} is a subset of {i >= t}. QED

**Lemma 2 (one pass gives all t).** For fixed pi the degrees d_0..d_{n-1} do not depend on t,
therefore a single elimination pass determines w(t) for every t via a suffix maximum, in O(n).

**Lemma 3 (staircase = Pareto set of a permutation).** (w(t), t) is dominated by some
(w(t'), t') iff exists t' < t with w(t') = w(t) (by Lemma 1, t' < t gives w(t') >= w(t); dominance
needs <=, hence equality; t' > t cannot dominate since the second objective would be worse).
So the non-dominated points of pi are exactly {(w(t), t) : t = 0 or w(t-1) > w(t)} (<= min(n, Delta_pi+1) points).

**Corollary (t-repair).** For any (pi, t), replacing t by the smallest t' with w(t') = w(t) gives a
point that is never worse in either objective. The algorithm applies it after every evaluation, so t
never has to be "searched" separately from pi: it is chosen from the staircase.

**Lemma 4 (diagonal bound).** d_i <= n-1-i, hence w(t) <= n-1-t. Every point of every front lies below
the diagonal, which justifies the reference point (n, n).

## 2. Cost of one fitness evaluation F(n)

Elimination with sets: vertex i touches each of its d_i neighbours and merges a set of size d_i into
it, so T = O(n + m) (copy) + O(sum_i d_i^2) <= O(n * Delta_pi^2). Since d_i <= n-1-i,
sum d_i^2 <= sum_{j<n} j^2 = O(n^3) (attained by the complete graph). So **F(n) = O(n + m + sum d_i^2) = O(n^3)** worst case.
Space: O(n + |E+|) live entries, O(n^2) worst case.

Bitset variant: each neighbour update costs O(n/w) machine words (w = word size): T = O(|E+| * n / w) = O(n^3 / w) worst
case, space O(n^2/w) words. In CPython the constant factors favour sets (measured, see
`experiments/profile_evaluator.py` and the results table in the README); the bitset version uses much less memory.

Adjacency-matrix reference (the ESA style): copying the matrix O(n^2) + for each vertex building
d_i^2 entries: O(n^2 + sum d_i^2) time, O(n^2) space - this is the conservative O(n^3) bound.

Early-abort evaluation (local search): stops at the first torso vertex whose degree exceeds the bound; same worst case,
much cheaper on rejected moves.

## 3. Other components

| component | time | space |
|---|---|---|
| staircase + suffix max | O(n) | O(n) |
| archive insertion (bisect + list shift) | O(log k) search + O(k) memmove, amortised removals | O(k n) (perms) |
| exact 2-D hypervolume | O(k log k) | O(k) |
| order crossover / swap / insertion / inversion | O(n) each | O(n) |
| fast non-dominated sorting (2 objectives, N = 2P) | O(N^2) | O(N^2) |
| crowding distance | O(N log N) | O(N) |
| min-degree heuristic | O((n + \|E+\|) log n) | O(n + \|E+\|) |

## 4. Whole algorithms (B evaluations)

* Random search, greedy restarts, single-objective GA, NSGA-II, hybrid: **O(B * F(n))** dominated by evaluation,
  plus O(B * n) for operators and, for NSGA-II/hybrid, O((B/P) * P^2) = O(B * P) for sorting.
  With P << F(n)/n these overheads are negligible, which the profiler confirms.
* Hybrid: local search spends at most ls_fraction * B evaluations, so the asymptotic bound is unchanged.
* Memory: O(P * n) population + O(k * n) archive + O(F-space) of one evaluation.

All of the above are upper bounds; the tight cost of an instance is governed by sum d_i^2 of the orderings the search visits
(far below n^3 for good orderings, close to it for random ones: see the profiler output).
