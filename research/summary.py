"""Validate every measured slot. Compute ratios only on the complete shape x seed grid."""

import itertools
import json
import re
from collections import Counter, defaultdict
from statistics import geometric_mean as gm
from statistics import median

from common import OUT, read_csv, write_csv

M = (8, 128, 1024)


def gpu(label):
    path = OUT / "gpu" / label
    plan = json.loads((path / "plan.json").read_text())
    assert int((path / "exit.txt").read_text()) == 0
    log = [
        json.loads(s) for s in (path / "raw.jsonl").read_text().splitlines() if s.startswith("{")
    ]
    assert log[-1]["kind"] == "complete"
    names = plan.get("cases") or [r["name"] for group in plan["groups"].values() for r in group]
    checks, times = {}, {}
    for r in log:
        if r["kind"] not in ("check", "times"):
            continue
        key = (r["name"], r["seed"], r["m"])
        if r["kind"] == "check":
            assert key not in checks
            checks[key] = r
        else:
            assert key not in times and len(r["raw"]) == plan["samples"]
            assert median(r["raw"]) == r["us"] and r["us"] > 0
            times[key] = r["us"]
    assert set(checks) == set(itertools.product(names, plan["seeds"], M))
    assert {k for k, c in checks.items() if c["ok"]} == set(times)
    return [
        (
            dict(
                label=label,
                name=n,
                seed=s,
                m=m,
                ok=v["ok"],
                first=v["first"],
                replay=v.get("replay", ""),
                us=times.get((n, s, m), ""),
            )
        )
        for (n, s, m), v in checks.items()
    ]


def aggregate(slots, cases):
    groups = defaultdict(dict)
    for x in slots:
        groups[x["label"], x["name"]][x["seed"], x["m"]] = x
    for (label, name), data in sorted(groups.items()):
        meta = cases.get(name)
        parent = ""
        if meta:
            parent = meta["task"][0] + meta["parent_archive"]
        if re.match("d[0-9]+_u", name):
            parent = name.partition("_")[0]
        if label.startswith("cross") and name.startswith("repeat_down-38"):
            parent = "d56"
        bad = sum(not x["ok"] for x in data.values())

        def mean(m=None):
            reads = [x for (_, shape), x in data.items() if m in (None, shape)]
            return round(gm(x["us"] for x in reads), 5) if all(x["ok"] for x in reads) else ""

        ratio = lo = hi = ""
        if parent and not bad:
            base = groups[label, parent]
            assert data.keys() == base.keys()
            rel = {k: base[k]["us"] / x["us"] for k, x in data.items()}
            ratio = round(gm(rel.values()), 6)
            seed = [
                gm(v for (i, m), v in rel.items() if i == s) for s in sorted({s for s, m in rel})
            ]
            lo, hi = round(min(seed), 6), round(max(seed), 6)
        yield dict(
            label=label,
            name=name,
            parent=parent,
            checks=len(data),
            bad=bad,
            max_first_error=max(x["first"] for x in data.values() if x["first"] is not None),
            **{f"m{m}_us": mean(m) for m in M},
            us=mean(),
            speedup=ratio,
            lowest_seed=lo,
            highest_seed=hi,
        )


def contrast(slots, pairs):
    tab = defaultdict(dict)
    for x in slots:
        tab[x["label"], x["name"]][x["seed"], x["m"]] = x["us"]
    for label, a in sorted(tab):
        for base, variant in pairs:
            if a != base or (label, variant) not in tab:
                continue
            before, after = tab[label, a], tab[label, variant]
            assert set(before) == set(after)
            r = {k: v / after[k] for k, v in before.items()}

            def geom(vs):
                return round(gm(vs), 6)

            by_seed = [
                geom(v for (s, m), v in r.items() if s == seed)
                for seed in sorted({s for s, m in r})
            ]
            yield dict(
                label=label,
                base=base,
                variant=variant,
                ratio=geom(r.values()),
                fastest_seed=max(by_seed),
                slowest_seed=min(by_seed),
                by_seed=" ".join(map(str, by_seed)),
                **{f"m{shape}": geom(v for (_, m), v in r.items() if m == shape) for shape in M},
            )


def costs(scores, results):
    measured = {(x["label"], x["name"]): x for x in results}
    for (mode, arm), group in itertools.groupby(
        sorted(scores, key=lambda r: (r["mode"], r["arm"])), lambda r: (r["mode"], r["arm"])
    ):
        rows = list(group)
        counts = Counter(x["result"] for x in rows)
        tests = [
            measured.get(
                (
                    {"repeat": "replication", "scope": "scope"}.get(mode, "confirm"),
                    mode + "_" + x["case"],
                )
            )
            for x in rows
        ]
        tested = [x for x in tests if x]
        yield dict(
            mode=mode,
            arm=arm,
            n=len(rows),
            **{
                k: counts[k]
                for k in ["novel", "repeat", "exhausted", "max_tokens", "build", "range", "format"]
            },
            empty=sum(
                not json.loads((OUT / mode / (r["case"] + ".json")).read_text())
                .get("answer", "")
                .strip()
                for r in rows
            ),
            **{
                k: sum(int(r[k]) for r in rows)
                for k in ["uncached", "cached", "tokens", "thinking"]
            },
            seconds=round(sum(float(r["seconds"]) for r in rows), 3),
            tested=len(tested),
            passed=sum(x["bad"] == 0 for x in tested),
            parent_gain_gt_1p5=sum(bool(x["speedup"]) and x["speedup"] > 1.015 for x in tested),
        )


def main():
    labels = ["pilot", "confirm", "transfer", "replication", "eager2"]
    for l in ("cross2", "scope", "cross3", "scope2"):
        f = OUT / "gpu" / l / "exit.txt"
        if f.exists() and f.read_text().strip() == "0":
            labels.append(l)
    slots = [x for label in labels for x in gpu(label)]
    write_csv(OUT / "measurements.csv", slots)
    cases = {
        r["name"]: r
        for f in ("reviewed", "rep_checked", "transfer")
        for r in read_csv(OUT / (f + ".csv"))
        if "_" in r["name"]
    }
    if (OUT / "scope_checked.csv").exists():
        cases.update(
            {r["name"]: r for r in read_csv(OUT / "scope_checked.csv") if "_" in r["name"]}
        )
    results = list(aggregate(slots, cases))
    write_csv(OUT / "gpu.csv", results)
    pairs = [
        ("d45", "d56"),
        ("d45", "d58"),
        ("d40", "d42_u3"),
        ("d44", "d42_u3"),
        ("d40", "d43_u3"),
        ("d44", "d43_u3"),
        ("d40", "d44"),
        ("d44", "d42_u3_scan"),
        ("d42_u3", "d42_u3_scan"),
        ("d56", "repeat_down-38-retire-0"),
        ("d45", "repeat_down-38-retire-0"),
        ("d57", "repeat_down-38-retire-0"),
        ("d58", "repeat_down-38-retire-0"),
    ]
    pairs.extend(
        (x, y) for x in ("d40", "d43", "d43_u3", "d44") for y in ("d43_u3_scan", "d43_u3_rep")
    )
    pairs.extend((x, y) for x in ("d29", "d30") for y in ("d33_u3", "d37_u3", "d39_u3"))
    write_csv(OUT / "contrasts.csv", contrast(slots, pairs))
    write_csv(OUT / "budget.csv", costs(read_csv(OUT / "scores.csv"), results))
    print(len(slots), "checks", sum(not x["ok"] for x in slots), "failed")
    print(len(results), "candidate x run pairs")


if __name__ == "__main__":
    main()
