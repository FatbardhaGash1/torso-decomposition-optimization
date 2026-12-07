Paired statistical tests for final hypervolume (hybrid vs others)
Primary test: paired Wilcoxon signed-rank, exact, two-sided.
Pairing is by the same seed label. Algorithms may consume their RNG streams differently.
Holm correction is applied across comparisons within this graph.

| algo | pairs | wins | ties | losses | median_delta | mean_delta | W | p-value | Holm p-value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 5 | 5 | 0 | 0 | 0.190626 | 0.195078 | 0.0 | 0.062500 | 0.125000 |
| nsga2 | 5 | 5 | 0 | 0 | 0.191393 | 0.194467 | 0.0 | 0.062500 | 0.125000 |

Interpretation: positive delta means the reference algorithm has higher hypervolume.
A p-value below 0.05 is conventionally considered statistically significant; interpret it alongside the number of seeds and effect size.
