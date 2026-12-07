import itertools
import random
import unittest

import _path  # noqa: F401
from torso.evaluator import (elimination_degrees_bits, elimination_degrees_bits_bounded,
                             elimination_degrees_naive, elimination_degrees_sets,
                             elimination_degrees_sets_bounded, repair_t,
                             staircase, suffix_max, width)
from torso.graph_io import Graph
from torso.instances import erdos_renyi, grid, make_instance
from torso.pareto import filter_nondominated


def complete(n):
    return Graph.from_edges(n, [(i, j) for i in range(n) for j in range(i + 1, n)])


class KnownGraphs(unittest.TestCase):
    def test_path(self):
        g = Graph.from_edges(5, [(i, i + 1) for i in range(4)])
        d = elimination_degrees_bits(g.adj_bits, [0, 1, 2, 3, 4])
        self.assertEqual(d, [1, 1, 1, 1, 0])

    def test_complete(self):
        n = 7
        g = complete(n)
        perm = list(range(n))
        random.Random(1).shuffle(perm)
        self.assertEqual(elimination_degrees_bits(g.adj_bits, perm), [n - 1 - i for i in range(n)])

    def test_cycle(self):
        n = 8
        g = Graph.from_edges(n, [(i, (i + 1) % n) for i in range(n)])
        d = elimination_degrees_bits(g.adj_bits, list(range(n)))
        self.assertEqual(d, [2] * (n - 2) + [1, 0])

    def test_star_center_first_and_last(self):
        n = 6
        g = Graph.from_edges(n, [(0, i) for i in range(1, n)])
        self.assertEqual(elimination_degrees_bits(g.adj_bits, [0, 1, 2, 3, 4, 5])[0], n - 1)
        self.assertEqual(max(elimination_degrees_bits(g.adj_bits, [1, 2, 3, 4, 5, 0])), 1)

    def test_single_vertex(self):
        g = Graph.from_edges(1, [])
        d = elimination_degrees_bits(g.adj_bits, [0])
        self.assertEqual(d, [0])
        self.assertEqual(staircase(suffix_max(d)), [(0, 0)])


class CrossCheck(unittest.TestCase):
    def test_three_implementations_agree(self):
        rng = random.Random(7)
        for seed in range(25):
            n = rng.randint(2, 40)
            g = erdos_renyi(n, rng.uniform(1, 6), seed)
            perm = list(range(n))
            rng.shuffle(perm)
            a = elimination_degrees_naive(g.adjacency_matrix(), perm)
            b = elimination_degrees_sets(g.adj_sets, perm)
            c = elimination_degrees_bits(g.adj_bits, perm)
            self.assertEqual(a, b)
            self.assertEqual(b, c)

    def test_structured_graphs(self):
        for g in (grid(5, 6), make_instance("ba:60", 3), make_instance("cp:60", 3)):
            perm = list(range(g.n))
            random.Random(5).shuffle(perm)
            self.assertEqual(elimination_degrees_naive(g.adjacency_matrix(), perm),
                             elimination_degrees_bits(g.adj_bits, perm))

    def test_inputs_not_mutated(self):
        g = erdos_renyi(30, 4, 1)
        before_bits = list(g.adj_bits)
        before_sets = [set(s) for s in g.adj_sets]
        perm = list(range(30))
        elimination_degrees_bits(g.adj_bits, perm)
        elimination_degrees_sets(g.adj_sets, perm)
        self.assertEqual(before_bits, g.adj_bits)
        self.assertEqual(before_sets, g.adj_sets)


class Staircase(unittest.TestCase):
    def test_staircase_is_exact_nondominated_set(self):
        rng = random.Random(3)
        for _ in range(200):
            n = rng.randint(1, 30)
            deg = [rng.randint(0, 6) for _ in range(n)]
            sm = suffix_max(deg)
            allpts = [(width(deg, t), t) for t in range(n)]
            self.assertEqual(staircase(sm), filter_nondominated(allpts))

    def test_repair_never_worsens(self):
        rng = random.Random(4)
        for _ in range(200):
            n = rng.randint(1, 30)
            sm = suffix_max([rng.randint(0, 6) for _ in range(n)])
            for t in range(n):
                t2 = repair_t(sm, t)
                self.assertTrue(t2 <= t and sm[t2] == sm[t])
                self.assertTrue(t2 == 0 or sm[t2 - 1] > sm[t2])

    def test_diagonal_bound(self):
        g = erdos_renyi(25, 5, 2)
        perm = list(range(25))
        random.Random(1).shuffle(perm)
        sm = suffix_max(elimination_degrees_bits(g.adj_bits, perm))
        for t in range(25):
            self.assertLessEqual(sm[t], 25 - 1 - t)


class Bounded(unittest.TestCase):
    def test_bounded_matches_full(self):
        rng = random.Random(11)
        for seed in range(30):
            n = rng.randint(3, 35)
            g = erdos_renyi(n, 4, seed)
            perm = list(range(n))
            rng.shuffle(perm)
            full = elimination_degrees_bits(g.adj_bits, perm)
            t = rng.randrange(n)
            w = width(full, t)
            for bound in (max(0, w - 1), w, w + 1):
                for fn, arg in ((elimination_degrees_bits_bounded, g.adj_bits),
                                (elimination_degrees_sets_bounded, g.adj_sets)):
                    out = fn(arg, perm, t, bound)
                    if w <= bound:
                        self.assertEqual(out, full)
                    else:
                        self.assertIsNone(out)


if __name__ == "__main__":
    unittest.main()
