"""Do not use full-image inequality alone as evidence that execution changed."""

import json
import statistics as st
from collections import Counter, defaultdict

from atlas import R
from common import HERE, jsonl, read_csv, write_csv
from panel import features


def sign(x):
    return (x > 0) - (x < 0)


def metrics(a, b):
    def values(z, k):
        return [v[k] for v in z["entries"].values()]

    def target(z, pat):
        return next((v["reg"] for k, v in z["entries"].items() if pat in k), None)

    def delta(pat):
        x = target(a, pat)
        y = target(b, pat)
        return y - x if x is not None and y is not None else ""

    if a["rc"] or b["rc"]:
        return dict.fromkeys(
            [
                "samebin",
                "sametext",
                "reg",
                "spill",
                "bm8",
                "bm24",
                "mma",
                "wg",
                "subset",
            ],
            "",
        )
    x, y = values(a, "text"), values(b, "text")
    assert all(x + y)
    return dict(
        samebin=int(a["cubin"] == b["cubin"]),
        sametext=int(sorted(x) == sorted(y)),
        reg=max(values(b, "reg")) - max(values(a, "reg")),
        spill=sum(values(b, "spill")) - sum(values(a, "spill")),
        bm8=delta("down_kernelILi8E"),
        bm24=delta("down_kernelILi24E"),
        mma=delta("5k_mmaE"),
        wg=delta("4k_wgE"),
        subset=int(set(y) < set(x)),
    )


def analyze():
    data = jsonl(R / "builds.jsonl")
    builds = {
        z["sha"]: z
        for f in ["builds", "path_refs", "spell_builds"]
        for z in jsonl(R / (f + ".jsonl"))
    }
    builds.update({r["sha"]: r for r in features().values()})
    meta = read_csv(R / "points.csv")
    pairs = defaultdict(dict)
    for z in meta:
        pairs[z["axis"], int(z["archive"])][int(z["value"])] = z
    changes = []

    def record(axis, n, x, y, a, b):
        c, d = builds[a], builds[b]
        changes.append(
            dict(
                axis=axis,
                archive=n,
                before=x,
                after=y,
                valid=int(c["rc"] == d["rc"] == 0),
                **metrics(c, d),
            )
        )

    for (axis, n), vals in pairs.items():
        for i, j in {
            "ring": [(2, 4), (4, 8)],
            "scanU": [(12, 4), (12, 1), (4, 1)],
            "stageU": [(1, 3), (1, 2)],
            "smallPair": [(256, 512), (256, 128)],
            "none": [],
        }[axis]:
            if not {i, j} <= vals.keys():
                continue
            record(axis, n, i, j, vals[i]["sha"], vals[j]["sha"])
    for n, (count, a, b) in json.loads((R / "spell_map.json").read_text()).items():
        record("spelling", int(n), "bare", int(count), a, b)
    write_csv(R / "resource_pairs.csv", changes)
    summary = []
    for k in dict.fromkeys((x["axis"], x["before"], x["after"]) for x in changes):
        r = [z for z in changes if (z["axis"], z["before"], z["after"]) == k]
        v = [z for z in r if z["valid"]]
        fields = ["reg", "spill", "bm8", "bm24", "mma", "wg"]
        signs = {
            f: tuple(sum(z[f] != "" and sign(z[f]) == s for z in v) for s in [-1, 0, 1])
            for f in fields
        }
        summary.append(
            dict(
                axis=k[0],
                before=k[1],
                after=k[2],
                total=len(r),
                valid=len(v),
                samebin=sum(z["samebin"] for z in v),
                sametext=sum(z["sametext"] for z in v),
                subset=sum(z["subset"] for z in v),
                **signs,
            )
        )
        print(
            *list(summary[-1].values())[:8], {f: t for f, t in signs.items() if sum(t)}
        )
    write_csv(R / "resource_summary.csv", summary)
    print(
        "elapsed, worker, median",
        max(z["end"] for z in data) - min(z["begin"] for z in data),
        sum(z["seconds"] for z in data),
        st.median(z["seconds"] for z in data if z["status"] == "compiled"),
    )
    print(
        "unique",
        len(set(z["cubin"] for z in data if not z["rc"])),
        Counter((r["status"], r["rc"]) for r in data),
    )
    # Cost accounting for historical batch processing and fresh language-model calls
    prices = []
    for label in ("confirm", "transfer", "replication"):
        d = HERE / "results/gpu" / label
        t = jsonl(d / "raw.jsonl")
        plan = json.loads((d / "plan.json").read_text())
        for key in ["down", "gate16"]:
            times = [z for z in t if z.get("task") == key and z["kind"] == "times"]
            if not times:
                continue
            n = plan["calls"]
            samples = sum(len(r["raw"]) for r in times)
            secs = sum(
                z["seconds"] for z in t if z["kind"] == "batch" and z["task"] == key
            )
            prices.append(
                dict(
                    label=label,
                    task=key,
                    arms=len({r["name"] for r in times}),
                    checks=sum(
                        z.get("task") == key and z["kind"] == "check" for z in t
                    ),
                    timed=len(times),
                    timed_calls=samples * n,
                    event_s=sum(sum(r["raw"]) for r in times) * n / 1e6,
                    window_s=secs,
                )
            )
    write_csv(R / "cost.csv", prices)
    print(prices[:2])


if __name__ == "__main__":
    analyze()
