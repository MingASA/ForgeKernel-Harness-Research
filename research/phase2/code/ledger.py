"""Reconstruct all requests. Compute heldout decisions with failure costs retained."""

import statistics as st
from collections import Counter

from common import jsonl, write_csv
from effects import gm, read_table
from evaluate import dollars
from hybrid import EARLY, R, arms
from panel import MS, SEEDS
from retrieval import cases


def ledger():
    groups = dict(
        arena=[z for f in sorted((R / "arena").glob("*.jsonl")) for z in jsonl(f)],
        overlap=[z["model"] for z in jsonl(R / "overlap.jsonl")],
    )
    for k in ["transfer_trials", "strict_trials", "retrieval"]:
        groups[k] = jsonl(R / (k + ".jsonl"))
    records = []
    for k, rows in groups.items():
        times = [
            (r["start"], r["end"] if "end" in r else r["start"] + r["seconds"])
            for r in rows
        ]
        records.append(
            dict(
                group=k,
                requests=len(rows),
                invalid=sum("error" in r for r in rows),
                uncached=sum(dollars(r)[0] for r in rows),
                cached=sum(dollars(r)[1] for r in rows),
                output=sum(dollars(r)[2] for r in rows),
                thinking=sum(
                    r["usage"]
                    .get("output_tokens_details", {})
                    .get("thinking_tokens", 0)
                    for r in rows
                ),
                tokens=sum(sum(dollars(r)) for r in rows),
                request_s=sum(b - a for a, b in times),
                span_s=max(b for a, b in times) - min(a for a, b in times),
            )
        )
    write_csv(R / "accounting.csv", records)
    print(
        "inference totals",
        {k: round(sum(r[k] for r in records), 2) for k in list(records[0])[1:]},
    )
    summary = []
    for k in ("builds", "features", "hybrid", "path_refs", "spell_builds", "overlap"):
        if k == "features":
            from panel import features

            rows = list(features().values())
        elif k == "overlap":
            rows = [b for z in jsonl(R / "overlap.jsonl") for b in z["builds"].values()]
        else:
            rows = jsonl(R / (k + ".jsonl"))
        summary.append(
            dict(
                group=k,
                attempts=sum(z["seconds"] > 0 for z in rows),
                cached=sum(z["seconds"] == 0 for z in rows),
                failures=sum(z["rc"] != 0 for z in rows),
                worker_s=sum(z["seconds"] for z in rows),
            )
        )
    write_csv(R / "compiles.csv", summary)
    print(
        "build totals",
        {k: round(sum(r[k] for r in summary), 2) for k in list(summary[0])[1:]},
    )


def assess():
    table = read_table()

    def gain(p, sc, ms=MS, hold=True):
        a, b = arms(p, sc)
        if p in EARLY:
            seeds = [160001]
            label = "transfer"
        else:
            seeds = SEEDS[1:] if hold else SEEDS[:1]
            label = "confirm"
        return gm(
            table[label, a, s, m] / table[label, b, s, m] for m in ms for s in seeds
        )

    items = {(p, m, i, sc): (q, eg) for (p, m, i, q), sc, eg in cases()}
    rows = []
    for r in jsonl(R / "retrieval.jsonl"):
        p, sc, m, i = r["parent"], r["scan"], r["mode"], r["rep"]
        q, eg = items.pop((p, m, i, sc))
        assert q == r["request"]["messages"][0]["content"] and eg == r["examples"]
        d = r.get("decision", {})
        buy = d.get("measure", False)
        win = gain(p, sc) > 1
        correct = lambda key, ms: int(
            d.get(key) == ("faster" if gain(p, sc, ms) > 1 else "slower")
        )
        rows.append(
            dict(
                p=p,
                scan=sc,
                mode=m,
                rep=i,
                examples=" ".join(map(str, eg)),
                error=int("error" in r),
                buy=int(buy),
                opportunity=int(win),
                miss=int(win and not buy),
                waste=int(buy and not win),
                small=correct("small", MS[:2]),
                large=correct("large", MS[2:]),
                locked=gain(p, sc) if buy and gain(p, sc, hold=False) > 1 else 1,
                all=max(1, gain(p, sc)),
                tokens=sum(dollars(r)),
                sec=r["end"] - r["start"],
            )
        )
    assert not items
    write_csv(R / "retrieval_decisions.csv", rows)
    results = []
    for sc in (0, 1, "pooled"):
        for m in ("none", "uniform", "last", "nearest", "shuffle"):
            subset = [r for r in rows if r["mode"] == m and sc in (r["scan"], "pooled")]
            out = dict(
                scan=sc,
                mode=m,
                n=len(subset),
                **{
                    k: sum(z[k] for z in subset)
                    for k in [
                        "error",
                        "opportunity",
                        "buy",
                        "miss",
                        "waste",
                        "small",
                        "large",
                    ]
                },
                speed=gm(z["locked"] for z in subset),
                ceiling=gm(z["all"] for z in subset),
                tokens=st.mean(z["tokens"] for z in subset),
                seconds=st.mean(z["sec"] for z in subset),
            )
            results.append(out)
            print(*(round(z, 4) if type(z) == float else z for z in out.values()))
    write_csv(R / "retrieval_summary.csv", results)
    print("probability of positive support", st.mean(gain(p, 0) > 1 for p in EARLY))
    print(
        "nearest",
        Counter((z["p"], z["examples"]) for z in rows if z["mode"] == "nearest"),
    )


if __name__ == "__main__":
    ledger()
    assess()
