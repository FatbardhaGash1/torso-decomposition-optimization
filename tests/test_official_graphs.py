import os
import unittest

import _path  # noqa: F401
from torso.graph_io import load_graph


ROOT = os.path.dirname(os.path.dirname(__file__))
DATA = os.path.join(ROOT, "data")
EXPECTED = {
    "easy.gr": (1357, 2280),
    "medium.gr": (1399, 13799),
    "hard.gr": (2426, 253895),
}

class OfficialGraphTests(unittest.TestCase):
    def test_all_instances_load_with_expected_dimensions(self):
        for filename, expected in EXPECTED.items():
            with self.subTest(filename=filename):
                path = os.path.join(DATA, filename)
                self.assertTrue(os.path.isfile(path), f"missing {path}")
                graph = load_graph(path)
                self.assertEqual((graph.n, graph.m), expected)
                self.assertEqual(len(graph.adj_sets), graph.n)
                self.assertEqual(len(graph.adj_bits), graph.n)

    def test_graphs_are_simple_and_undirected(self):
        for filename in EXPECTED:
            with self.subTest(filename=filename):
                graph = load_graph(os.path.join(DATA, filename))
                self.assertTrue(all(u not in nbrs for u, nbrs in enumerate(graph.adj_sets)))
                for u, nbrs in enumerate(graph.adj_sets):
                    for v in nbrs:
                        self.assertIn(u, graph.adj_sets[v])


if __name__ == "__main__":
    unittest.main()
