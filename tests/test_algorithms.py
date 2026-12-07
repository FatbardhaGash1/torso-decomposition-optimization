import os
import random
import tempfile
import unittest

import _path  # noqa: F401
from torso.baselines import ga_hv, greedy_heuristic, random_search
from torso.evaluator import Evaluator, elimination_degrees_naive, width
from torso.graph_io import load_graph, save_graph_gr
from torso.heuristics import min_degree_order, min_fill_order
from torso.instances import erdos_renyi, make_instance
from torso.nsga2 import NSGA2Config, run_nsga2
from torso.operators import (bottleneck_move, insertion_mutation, inversion_mutation,
                             is_permutation, order_crossover, random_mutation, swap_mutation)
from torso.problem import TorsoProblem


class OperatorTests(unittest.TestCase):
    def test_all_operators_return_valid_permutations(self):
        rng = random.Random(0)
        for n in (1, 2, 3, 10, 57):
            a = list(range(n))
            rng.shuffle(a)
            b = list(range(n))
            rng.shuffle(b)
            deg = [rng.randint(0, 5) for _ in range(n)]
            for _ in range(200):
                self.assertTrue(is_permutation(order_crossover(a, b, rng), n))
                self.assertTrue(is_permutation(swap_mutation(a, rng), n))
                self.assertTrue(is_permutation(insertion_mutation(a, rng, window=3), n))
                self.assertTrue(is_permutation(inversion_mutation(a, rng, max_len=4), n))
                self.assertTrue(is_permutation(random_mutation(a, rng), n))
                self.assertTrue(is_permutation(bottleneck_move(a, deg, rng.randrange(n), rng), n))

    def test_inputs_unchanged(self):
        rng = random.Random(1)
        a, b = list(range(12)), list(range(12))[::-1]
        a0, b0 = list(a), list(b)
        order_crossover(a, b, rng)
        random_mutation(a, rng)
        self.assertEqual((a, b), (a0, b0))


class HeuristicTests(unittest.TestCase):
    def test_orders_are_permutations(self):
        g = make_instance("cp:80", 1)
        rng = random.Random(0)
        self.assertTrue(is_permutation(min_degree_order(g.adj_sets, rng), g.n))
        self.assertTrue(is_permutation(min_fill_order(g.adj_sets, rng), g.n))

    def test_min_degree_good_on_tree(self):
        n = 40
        g = Graph = __import__("torso.graph_io", fromlist=["Graph"]).Graph.from_edges(
            n, [(i, (i - 1) // 2) for i in range(1, n)])
        perm = min_degree_order(g.adj_sets, random.Random(0))
        from torso.evaluator import elimination_degrees_bits
        self.assertLessEqual(max(elimination_degrees_bits(g.adj_bits, perm)), 1)  # treewidth 1


class AlgorithmTests(unittest.TestCase):
    def _check_archive(self, problem):
        """Every archived solution must re-evaluate (with the independent naive
        evaluator) to exactly the (w, t) it is stored with."""
        mat = problem.graph.adjacency_matrix()
        self.assertGreater(len(problem.archive), 0)
        for w, t, perm in problem.archive.solutions():
            self.assertTrue(is_permutation(list(perm), problem.n))
            self.assertTrue(0 <= t < problem.n)
            self.assertEqual(width(elimination_degrees_naive(mat, list(perm)), t), w)

    def test_all_algorithms_produce_valid_verified_fronts(self):
        g = make_instance("cp:40", 2)
        runs = {
            "random": lambda p, r: random_search(p, r),
            "greedy": lambda p, r: greedy_heuristic(p, r, use_min_fill=True),
            "ga": lambda p, r: ga_hv(p, r, pop_size=20),
            "nsga2": lambda p, r: run_nsga2(p, NSGA2Config(pop_size=20), r),
            "hybrid": lambda p, r: run_nsga2(
                p, NSGA2Config(pop_size=20, seed_fraction=0.2, ls_fraction=0.3, bottleneck_prob=0.3), r),
        }
        for name, fn in runs.items():
            with self.subTest(algo=name):
                p = TorsoProblem(g, budget=400)
                fn(p, random.Random(0))
                self.assertEqual(p.evals, 400)
                self._check_archive(p)

    def test_nsga2_small_budget_reserves_evaluations_for_offspring(self):
        g = make_instance("er:30", 4)
        p = TorsoProblem(g, budget=20, method="bits")
        run_nsga2(p, NSGA2Config(pop_size=60), random.Random(11))
        self.assertEqual(p.evals, 20)
        self._check_archive(p)

    def test_hybrid_small_budget_respects_local_search_reservation(self):
        g = make_instance("er:30", 5)
        p = TorsoProblem(g, budget=20, method="bits")
        run_nsga2(
            p,
            NSGA2Config(pop_size=60, seed_fraction=0.2, ls_fraction=0.3,
                        bottleneck_prob=0.3, ls_evals=40),
            random.Random(12),
        )
        self.assertEqual(p.evals, 20)
        self._check_archive(p)

    def test_reproducible_with_same_seed(self):
        g = make_instance("er:40", 1)
        hv = []
        for _ in range(2):
            p = TorsoProblem(g, budget=300)
            run_nsga2(p, NSGA2Config(pop_size=20), random.Random(5))
            hv.append((p.archive.points(), p.archive.hypervolume(p.ref)))
        self.assertEqual(hv[0], hv[1])

    def test_archive_hv_never_decreases(self):
        g = make_instance("cp:50", 1)
        p = TorsoProblem(g, budget=600)
        run_nsga2(p, NSGA2Config(pop_size=20, seed_fraction=0.2), random.Random(1))
        hvs = [h for _, _, h in p.trace]
        self.assertTrue(all(a <= b + 1e-9 for a, b in zip(hvs, hvs[1:])))


class IOTests(unittest.TestCase):
    def test_roundtrip_gr_and_edge_lists(self):
        g = erdos_renyi(30, 3, 1)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.gr")
            save_graph_gr(g, p, "test")
            h = load_graph(p)
            self.assertEqual((g.n, g.m, g.edges()), (h.n, h.m, h.edges()))
            q = os.path.join(d, "b.txt")
            with open(q, "w") as fh:
                fh.write("0 1\n1 2\n2 0\n2 2\n1 0\n")
            k = load_graph(q)
            self.assertEqual((k.n, k.m), (3, 3))


if __name__ == "__main__":
    unittest.main()
