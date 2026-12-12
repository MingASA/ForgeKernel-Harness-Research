"""Leakage controls, runnable with python3 research/literature/test_shadow.py."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shadow import FULL, MASKS, M, Point, replay, route


def uniform(rd, val, fail_at=None):
    return Point(
        rd * 10, rd, rd, fail_at, dict.fromkeys(FULL, val), dict.fromkeys(M, val)
    )


def actions(points):
    _, trace = replay(points, "toy", 100, "group1", 0.015)
    return [(x["parent"], x["promote"]) for x in trace]


class RouteTest(unittest.TestCase):
    def test_hidden_cells_and_future_do_not_change_decision(self):
        points = [uniform(1, 1), uniform(2, 1.05), uniform(3, 1.01)]
        a = actions(points)
        self.assertEqual(a, [(None, 1), (1, 0), (1, 1)])
        c = points[1]
        extra = {i: 0.01 for i in FULL if i not in MASKS["group1"]}
        points[1] = replace(c, ms=c.ms | extra, per_m=dict.fromkeys(M, 0.05))
        self.assertEqual(actions(points + [uniform(4, 0.01)])[:3], a)

    def test_recheck_clock(self):
        pts = [
            uniform(1, 1),
            uniform(2, 0.8, fail_at=35),
            uniform(3, 0.92),
            uniform(4, 0.92),
        ]
        self.assertEqual(actions(pts), [(None, 1), (1, 1), (2, 0), (1, 1)])

    def test_mask_must_be_exact(self):
        with self.assertRaises(AssertionError):
            route(MASKS["group1"], dict.fromkeys(FULL, 1), 1, 0.015)


if __name__ == "__main__":
    unittest.main()
