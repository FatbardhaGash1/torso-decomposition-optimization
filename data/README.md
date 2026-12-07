# data/

Included ESA SpOC-3 Challenge 1 graph instances:

| File | Vertices | Edges |
|---|---:|---:|
| `easy.gr` | 1,357 | 2,280 |
| `medium.gr` | 1,399 | 13,799 |
| `hard.gr` | 2,426 | 253,895 |

These files are stored in PACE `.gr` format (`p tw n m`, followed by 1-indexed
undirected edge pairs). The original supplied edge lists used 0-indexed vertices;
they were converted to PACE format and reloaded to verify that vertex and edge
counts were preserved.

Run `python -m unittest discover -s tests -v` from the project root to check that
all three files load with the expected dimensions and are simple undirected graphs.
