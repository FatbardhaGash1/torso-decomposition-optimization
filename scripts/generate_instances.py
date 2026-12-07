import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from torso.graph_io import save_graph_gr  # noqa: E402
from torso.instances import make_instance  # noqa: E402

out = os.path.join(os.path.dirname(__file__), "..", "data")
for spec in ["cp:200", "cp:500", "er:300:4", "ba:300", "grid:15x15"]:
    g = make_instance(spec, 0)
    path = os.path.join(out, "synthetic_" + spec.replace(":", "-") + ".gr")
    save_graph_gr(g, path, f"synthetic {spec}")
    print("wrote", path, g.n, g.m)
