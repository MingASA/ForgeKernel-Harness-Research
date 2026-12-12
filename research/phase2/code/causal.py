"""Strict prequential acquisition and a separate heldout score function."""

from itertools import combinations

from common import read_csv, write_csv
from controller import Observation, acquire
from effects import gm, read_table
from hybrid import EARLY, LATE, R, arms, manifests, reference
from panel import MS, SEEDS
from transfer2 import compact


def run():
    refs = reference()
    db = manifests()
    t = read_table()
    certified = {
        (r["small"], r["large"])
        for r in read_csv(R / "certificates.csv")
        if r["matched"] == "1"
    }
    parents = EARLY + LATE

    def vector(p):
        x, y = [compact(refs[db[n]["hash"]]) for n in arms(p, 0)]
        return tuple(b[0] - a[0] for a, b in zip(x, y))

    def gain(p, hold):
        label, seeds = (
            ("transfer", (160001, 170029, 180007)) if p in EARLY else ("confirm", SEEDS)
        )
        a, b = arms(p, 0)
        return tuple(
            gm(
                t[label, a, s, m] / t[label, b, s, m]
                for s in (seeds[1:] if hold else seeds[:1])
            )
            for m in MS
        )

    def buy(policy):
        history = []
        picks = {}
        for p in parents:
            v = vector(p)
            ok, cause = acquire(v, history, **policy)
            if ok:
                obs = Observation(v, gain(p, False))
                history.append(obs)
                picks[p] = (obs.gain, cause)
        return picks

    def evaluate(p, picks):
        a, b = arms(p, 0)
        if p not in picks:
            return 1.0, 1.0
        g = picks[p][0]
        v = gain(p, True)
        single = gm(v) if gm(g) > 1 else 1.0
        x, y = (b if g[0] * g[1] > 1 else a), (b if g[2] > 1 else a)
        if x != y and (x, y) not in certified:
            return single, single
        path = gm([v[0] if x == b else 1, v[1] if x == b else 1, v[2] if y == b else 1])
        return single, path

    rows = []
    for key, policy in {
        "always": dict(warmup=12),
        "greedy": {},
        "warm3": dict(warmup=3),
        "warm4": dict(warmup=4),
        "warm6": dict(warmup=6),
        "cover": dict(cover=True),
        "path": dict(per_entry=True),
    }.items():
        picks = buy(policy)
        rand = []
        complete = buy(dict(warmup=12))
        allvalues = {p: evaluate(p, complete) for p in parents}
        for chosen in combinations(parents, len(picks)):
            rand.append(gm(allvalues[p][0] if p in chosen else 1.0 for p in parents))
        result = [evaluate(p, picks) for p in parents]
        rows.append(
            dict(
                policy=key,
                actions=len(picks),
                parents=" ".join(map(str, picks)),
                outside=" ".join(str(p) for p, r in picks.items() if r[1] == "outside"),
                misses=sum(p not in picks and gm(gain(p, True)) > 1 for p in parents),
                speed=gm(x[0] for x in result),
                uniform_same_count=gm(rand),
                path=gm(x[1] for x in result),
            )
        )
    write_csv(R / "causal.csv", rows)
    for r in rows:
        print(*r.values())
    print("vectors", [(p, vector(p)) for p in parents])
    # Only rank paths on seed 0. Multiple candidate selection is separately accounted for.
    data = []
    for lab, cohort, ss in [
        ("transfer", EARLY, (160001, 170029, 180007)),
        ("confirm", LATE, SEEDS),
    ]:
        for kind in ("native", "uniform", "path"):

            def latency(paths, seeds):
                return gm(
                    t[lab, paths[int(m == 1024)], s, m] for m in MS for s in seeds
                )

            opts = []
            for p in cohort:
                a, b = arms(p, 0)
                opts.extend(
                    [(f"d{p}", f"d{p}")] if kind == "native" else [(a, a), (b, b)]
                )
                if kind == "path":
                    opts.extend(pair for pair in ((a, b), (b, a)) if pair in certified)
            selected = min(opts, key=lambda w: latency(w, ss[:1]))
            data.append(
                dict(
                    label=lab,
                    kind=kind,
                    small=selected[0],
                    large=selected[1],
                    eligible=len(opts),
                    discover=latency(selected, ss[:1]),
                    test=latency(selected, ss[1:]),
                )
            )
    write_csv(R / "dispatch.csv", data)
    print([(r["kind"], r["small"], r["large"], round(r["test"], 3)) for r in data])


if __name__ == "__main__":
    run()
