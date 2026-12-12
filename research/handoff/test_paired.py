"""Unit checks on synthetic events, independent of the archives."""

import unittest
from copy import deepcopy

from paired import adjudicate, decisions


def pair(i, ratio, median, verdict="unconfirmed"):
    return {
        "iter": i,
        "sha": str(i),
        "ratio": ratio,
        "median_ratio": median,
        "cluster": "local",
        "window": "device",
        "verdict": verdict,
        "equivalence_ratio": 1.45,
        "samples": [
            {
                "job": f"{i}_{j}",
                "ratio": median,
                "node": "local",
                "workloads": [{"name": "m8"}],
            }
            for j in range(2)
        ],
    }


class Evidence(unittest.TestCase):
    def setUp(self):
        self.p = {
            1: pair(1, 1.4554, 1.43115),
            2: pair(2, 1.4551, 1.447),
            3: pair(3, 1.455, 1.45795, "target"),
        }
        self.lines = [
            "[loop] iter 1: paired parity NOT confirmed (median ratio 1.4312)",
            "[loop] meta: diagnosed -> R1",
            "[loop] iter 2: paired parity NOT confirmed (median ratio 1.4470)",
            "[loop] iter 3: same-job median ratio 1.4580",
            "[loop] meta: patch REVERT_PATCH (no gain: same-job ratio 1.4554 -> 1.4551)",
        ]
        self.lines[0] = self.lines[0].replace(
            "1.4312", format(self.p[1]["median_ratio"], ".4f")
        )
        self.lines[3] = self.lines[3].replace(
            "1.4580", format(self.p[3]["median_ratio"], ".4f")
        )

    def test_reorder(self):
        a, b, c = self.p.values()
        self.assertFalse(adjudicate([a], [b], a["ratio"], b["ratio"])[-1])
        self.assertTrue(adjudicate([a], [b, c], a["ratio"], b["ratio"])[-1])
        self.assertFalse(adjudicate([a], [b, c], a["ratio"], b["ratio"], 0.02)[-1])

    def test_invalid(self):
        a, b, c = self.p.values()
        for key, value in [
            ("window", "e2e"),
            ("cluster", "remote"),
            ("equivalence_ratio", 1.5),
            ("samples", b["samples"][:1]),
            ("samples", b["samples"][:1] * 2),
            ("verdict", "remeasure_unavailable"),
        ]:
            self.assertIsNone(
                adjudicate([a], [dict(b, **{key: value}), c], a["ratio"], b["ratio"])
            )
        d = deepcopy(b)
        d["samples"][0]["workloads"][0]["name"] = "m128"
        self.assertIsNone(adjudicate([a], [d, c], a["ratio"], b["ratio"]))
        d = deepcopy(b)
        d["samples"][0]["ratio"] += 0.1
        d["samples"][1]["ratio"] -= 0.1
        self.assertIsNone(adjudicate([a], [d, c], a["ratio"], b["ratio"]))

    def test_nonanticipation(self):
        self.assertTrue(next(decisions(self.lines, self.p, "test"))["flip"])
        late = self.lines[:3] + self.lines[4:] + self.lines[3:4]
        self.assertFalse(next(decisions(late, self.p, "test"))["flip"])
        resumed = self.lines[:1] + ["[forge] the loop: x"] + self.lines[1:]
        self.assertFalse(next(decisions(resumed, self.p, "test"))["eligible"])


if __name__ == "__main__":
    unittest.main()
