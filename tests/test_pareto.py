import itertools
import random
import unittest

import _path  # noqa: F401
from torso.pareto import (ParetoArchive, crowding_distance, dominates, fast_nondominated_sort,
                          filter_nondominated, hypervolume_2d)


def brute_nd(points):
    pts = set(points)
    return sorted((p for p in pts if not any(dominates(q, p) for q in pts)), key=lambda p: (p[1], p[0]))


def brute_hv(points, ref):
    rw, rt = ref
    area = 0
    for w in range(rw):
        for t in range(rt):
            if any(pw <= w and pt <= t for pw, pt in points):
                area += 1
    return area


class ParetoTests(unittest.TestCase):
    def test_filter_matches_bruteforce(self):
        rng = random.Random(1)
        for _ in range(200):
            pts = [(rng.randint(0, 12), rng.randint(0, 12)) for _ in range(rng.randint(1, 25))]
            self.assertEqual(filter_nondominated(pts), brute_nd(pts))

    def test_hypervolume_matches_grid_count(self):
        rng = random.Random(2)
        for _ in range(200):
            ref = (rng.randint(5, 15), rng.randint(5, 15))
            pts = [(rng.randint(0, 16), rng.randint(0, 16)) for _ in range(rng.randint(0, 12))]
            self.assertEqual(hypervolume_2d(pts, ref), brute_hv(pts, ref))

    def test_archive_matches_bruteforce_under_random_insertions(self):
        rng = random.Random(3)
        for _ in range(100):
            arch = ParetoArchive()
            pts = []
            for _ in range(rng.randint(1, 60)):
                p = (rng.randint(0, 15), rng.randint(0, 15))
                pts.append(p)
                arch.add(p[0], p[1], (0,))
                self.assertEqual(sorted(arch.points(), key=lambda q: (q[1], q[0])), brute_nd(pts))
            self.assertEqual(arch.ts, sorted(arch.ts))
            self.assertTrue(all(arch.ws[i] > arch.ws[i + 1] for i in range(len(arch) - 1)))

    def test_sorting_and_crowding(self):
        objs = [(1, 5), (2, 4), (3, 3), (4, 4), (5, 5), (2, 2)]
        fronts = fast_nondominated_sort(objs)
        self.assertEqual(sorted(fronts[0]), [0, 5])
        flat = sorted(i for f in fronts for i in f)
        self.assertEqual(flat, list(range(len(objs))))
        for a in fronts[0]:
            for b in fronts[0]:
                self.assertFalse(dominates(objs[a], objs[b]))
        d = crowding_distance([(1, 9), (5, 5), (9, 1)], [0, 1, 2])
        self.assertEqual(d[0], float("inf"))
        self.assertEqual(d[2], float("inf"))
        self.assertAlmostEqual(d[1], 2.0)


if __name__ == "__main__":
    unittest.main()
