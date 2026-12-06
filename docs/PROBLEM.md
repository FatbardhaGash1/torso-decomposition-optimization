# Problem definition (SpOC 3, Challenge 1: Torso Decompositions)

Source: Gecco'24 SpOC 3 competition paper (ACM DOI 10.1145/3638530.3664048) and the
ESA/SpOC3 repository. **Verify every detail against the official UDP file before reporting.**

**Input.** An undirected graph G = (V, E), V = {0, ..., n-1}.

**Decision vector.** x = [pi_0, ..., pi_{n-1}, t] where pi is a bijection V -> V
(pi_i is the vertex eliminated at position i) and t in {0, ..., n-1}.

**Elimination game.** Scan vertices in the order pi. When v is scanned, let N(v) be its
neighbours among the not yet eliminated vertices *in the current (filled) graph*; add all
missing edges between vertices of N(v) (fill edges), orient them according to pi, and remove v.
Let d_i = |N(pi_i)| be the out-degree of the i-th eliminated vertex.

**Torso.** The last n - t vertices of pi. Its *size* is n - t, its *width* is
w(pi, t) = max_{i >= t} d_i.

**Objectives (both minimised).**
1. f1 = w(pi, t)  - treewidth (upper bound) of the torso
2. f2 = t         - equivalent to maximising the torso size n - t

The result is a set of non-dominated decision vectors (a Pareto front). The competition
ranks fronts by hypervolume (reference point: see the official UDP; this project uses
(n, n) by default, which is valid because w <= n-1-t <= n-1 and t <= n-1).

**Things that must be confirmed with the official evaluator**
* order / sign of the two returned fitness values (this project reports (width, t));
* the hypervolume reference point;
* the submission file format and the maximum number of vectors per submission;
* vertex numbering of the instance files.
`scripts/verify_against_official.py` is a skeleton that automates the first check.
