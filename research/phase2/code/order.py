"""Descriptive order stress test. No examples from the second cohort reach the first."""

from collections import Counter
from functools import lru_cache
from itertools import permutations

from causal import (
    EARLY,
    LATE,
    MS,
    SEEDS,
    arms,
    compact,
    gm,
    manifests,
    read_table,
    reference,
)
from common import write_csv
from controller import Observation, acquire
from hybrid import R


def check():
    refs = reference()
    db = manifests()
    t = read_table()
    observations = {}
    winners = set()
    for p in EARLY + LATE:
        lab, seed = ("transfer", 160001) if p in EARLY else ("confirm", SEEDS[0])
        a, b = arms(p, 0)
        x, y = [compact(refs[db[n]["hash"]]) for n in [a, b]]
        obs = Observation(
            tuple(j[0] - i[0] for i, j in zip(x, y)),
            tuple(t[lab, a, seed, m] / t[lab, b, seed, m] for m in MS),
        )
        observations[p] = obs
        if gm(obs.gain) > 1:
            winners.add(p)

    def run(params):
        @lru_cache(None)
        def transition(history, p):
            ok, _ = acquire(
                observations[p].changes, [observations[v] for v in history], **params
            )
            return history + (p,) if ok else history

        def walk(history, seq):
            for p in seq:
                history = transition(history, p)
            return history

        # Compact equal ordered histories between cohorts. Resolve ties by acquisition order.
        # Clear the cache per prefix to bound memory.
        prefixes = Counter(walk((), order) for order in permutations(EARLY))
        counts = Counter()
        for hist, n in prefixes.items():
            transition.cache_clear()
            for tail in permutations(LATE):
                h = walk(hist, tail)
                counts[len(h), len(winners.difference(h))] += n
        assert sum(counts.values()) == 518400
        return counts

    result = []
    for label, policy in [
        ("greedy", {}),
        ("warm3", {"warmup": 3}),
        ("cover", {"cover": True}),
    ]:
        c = run(policy)
        print(
            label,
            sum(k * v for (k, missed), v in c.items()) / 518400,
            sum(missed * v for (k, missed), v in c.items()) / 518400,
            sum(v for (k, missed), v in c.items() if missed == 0) / 518400,
            flush=True,
        )
        result.extend(
            dict(policy=label, tests=k, misses=missed, orders=n)
            for (k, missed), n in sorted(c.items())
        )
    write_csv(R / "permutations.csv", result)


if __name__ == "__main__":
    check()
