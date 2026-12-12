"""Pair the observed points only within one run and one input seed."""

import itertools as it
import statistics as st
from collections import Counter

from atlas import R
from common import OUT, jsonl, read_csv, write_csv
from hybrid import EARLY, LATE, arms, manifests, reference
from panel import MS, PARENTS, SEEDS

gm = st.geometric_mean


def read_table():
    table = {}
    for r in read_csv(OUT / "measurements.csv"):
        if r["ok"] == "True":
            table[r["label"], r["name"], int(r["seed"]), int(r["m"])] = float(r["us"])
    return table


def test_hybrids():
    ref = reference()
    db = manifests()
    rows = []
    for z in jsonl(R / "hybrid.jsonl"):
        a, b = [ref[db[z[k]]["hash"]]["entries"] for k in ["small", "large"]]
        assert a.keys() == b.keys() and z["rc"] == 0
        bad = [k for k in a if z["entries"][k] != (b if "ILi24E" in k else a)[k]]
        rows.append(
            dict(
                p=z["p"],
                scan=z["scan"],
                small=z["small"],
                large=z["large"],
                sha=z["sha"],
                matched=int(not bad),
                mismatch=" ".join(bad),
            )
        )
    write_csv(R / "certificates.csv", rows)
    return rows


def effects():
    cert = test_hybrids()
    print("path match", Counter(z["matched"] for z in cert))
    table = read_table()
    out = []
    pairs = []
    policies = []
    cross = []
    for label, parents, seeds in [
        ("transfer", EARLY, [160001, 170029, 180007]),
        ("confirm", LATE, SEEDS),
    ]:

        def t(n, ss=seeds, ms=MS):
            return gm(table[label, n, s, m] for s in ss for m in ms)

        def choose(names, ms=MS):
            return min(names, key=lambda n: t(n, seeds[:1], ms))

        for p in parents:
            for scan in range(1 + (p in PARENTS)):
                a, b = arms(p, scan)

                def ratio(ss, ms=MS):
                    return t(a, ss, ms) / t(b, ss, ms)

                small, large = choose([a, b], MS[:2]), choose([a, b], MS[2:])
                winner = choose([a, b])
                ok = small == large or any(
                    r["matched"] and (r["small"], r["large"]) == (small, large)
                    for r in cert
                )
                delta = [
                    t(winner, [s])
                    / gm(
                        (
                            t(small, [s], [8]),
                            t(small, [s], [128]),
                            t(large, [s], [1024]),
                        )
                    )
                    for s in seeds[1:]
                ]
                out.append(
                    dict(
                        label=label,
                        p=p,
                        scan=scan,
                        u1=t(a),
                        u3=t(b),
                        speed=ratio(seeds),
                        low=min(ratio([s]) for s in seeds),
                        high=max(ratio([s]) for s in seeds),
                        **{f"m{m}": ratio(seeds, [m]) for m in MS},
                        single=winner,
                        small=small,
                        large=large,
                        matched=int(ok),
                        path_gain=gm(delta),
                        low_path=min(delta),
                        high_path=max(delta),
                    )
                )
            if p in PARENTS:
                a, b = arms(p, 0)
                c, d = arms(p, 1)

                # multiplicative residual, >1 = supermultiplicative
                def residual(ss):
                    return t(c, ss) * t(b, ss) / (t(a, ss) * t(d, ss))

                cross.append(
                    dict(
                        p=p,
                        base=t(a),
                        U=t(b),
                        S=t(c),
                        X=t(d),
                        Ugain=t(a) / t(b),
                        Sgain=t(a) / t(c),
                        Xgain=t(a) / t(d),
                        beyond_single=min(t(b), t(c)) / t(d),
                        residual=residual(seeds),
                        low=min(residual([s]) for s in seeds),
                        high=max(residual([s]) for s in seeds),
                    )
                )
        for p, q in it.combinations(parents, 2):
            (a, b), (c, d) = arms(p, 0), arms(q, 0)

            def flip(ss, margin):
                x, y = t(a, ss) / t(c, ss), t(b, ss) / t(d, ss)
                return int(min(x, y) < 1 / (1 + margin) and max(x, y) > 1 + margin)

            pairs.append(
                dict(
                    label=label,
                    p=p,
                    q=q,
                    ratio1=t(a) / t(c),
                    ratio3=t(b) / t(d),
                    flip=flip(seeds, 0),
                    both_1pct=flip(seeds, 0.01),
                    every_seed=sum(flip([s], 0) for s in seeds) == 3,
                    same_direction=all(
                        (t(a, [s]) < t(c, [s])) == (t(a) < t(c))
                        and (t(b, [s]) < t(d, [s])) == (t(b) < t(d))
                        for s in seeds
                    ),
                )
            )
        for n in range(1, 7):
            pool = parents[:n]
            ref = [f"d{p}" for p in pool]
            options = [arms(p, 0) for p in pool]
            carry = [
                ab[0 if not j else options[j - 1].index(choose(options[j - 1]))]
                for j, ab in enumerate(options)
            ]
            allopts = sum((list(opt) for opt in options), [])
            for method, names in [
                ("native", ref),
                ("U1", [x for x, y in options]),
                ("U3", [y for x, y in options]),
                ("inherit", carry),
                ("package", allopts),
            ]:
                # Inheriting the preceding winner requires buying both preceding
                # configurations, including those excluded from the returned shortlist.
                tests = 2 * n - 1 if method == "inherit" else len(names)
                w = choose(names)
                policies.append(
                    dict(
                        label=label,
                        n=n,
                        policy=method,
                        tests=tests,
                        selected=w,
                        discovery=t(w, seeds[:1]),
                        heldout=t(w, seeds[1:]),
                        relative=t(choose(ref), seeds[1:]) / t(w, seeds[1:]),
                        matched_cost_baseline=t(
                            choose([f"d{p}" for p in parents[:tests]]), seeds[1:]
                        )
                        / t(w, seeds[1:])
                        if tests <= len(parents)
                        else "",
                    )
                )
    for file, content in [
        ("effects", out),
        ("pairs", pairs),
        ("interactions", cross),
        ("prefix_policy", policies),
    ]:
        write_csv(R / (file + ".csv"), content)
    print(
        "flips",
        sum(x["flip"] for x in pairs),
        sum(x["both_1pct"] for x in pairs),
        sum(x["flip"] and x["same_direction"] for x in pairs),
        [(x["p"], x["q"]) for x in pairs if x["flip"] and x["same_direction"]],
    )
    for row in out:
        print(
            row["p"],
            row["scan"],
            " ".join(
                f"{row[k]:.3f}"
                for k in ["speed", "m8", "m128", "m1024", "path_gain", "low_path"]
            ),
            row["matched"],
        )
    for row in cross:
        print(
            "cross",
            row["p"],
            *(round(row[k], 4) for k in ["beyond_single", "residual", "low", "high"]),
        )


if __name__ == "__main__":
    effects()
