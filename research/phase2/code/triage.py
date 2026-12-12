"""Compare acquisition and deployment separately. Holdouts only score locked choices."""

from collections import Counter

from common import jsonl, write_csv
from effects import gm, read_table
from evaluate import dollars
from hybrid import EARLY, LATE, R, arms, manifests, reference
from panel import MS, SEEDS
from strict import prepare
from transfer2 import compact


def run():
    db = manifests()
    refs = reference()
    table = read_table()

    def rx(p):
        return [compact(refs[db[n]["hash"]]) for n in arms(p, 0)]

    def ratio(p, ms, hold):
        label, ss = (
            ("transfer", (160001, 170029, 180007)) if p in EARLY else ("confirm", SEEDS)
        )
        a, b = arms(p, 0)
        return gm(
            table[label, a, s, m] / table[label, b, s, m]
            for m in ms
            for s in (ss[1:] if hold else ss[:1])
        )

    rows = []

    def add(p, mode, i, test, small, large):
        xy = rx(p)
        v = ratio(p, MS, True)
        gain = ratio(p, MS, False) > 1
        a = ratio(p, MS[:2], True) > 1
        b = ratio(p, MS[2:], True) > 1
        rows.append(
            dict(
                p=p,
                group="early" if p in EARLY else "late",
                mode=mode,
                rep=i,
                resources=xy,
                small=a,
                large=b,
                guess_s=small,
                guess_l=large,
                correct_s=int(small == a),
                correct_l=int(large == b),
                buy=int(test),
                reject_win=int(not test and v > 1),
                miss5=int(not test and v > 1.05),
                accept_loss=int(test and v < 1),
                true_gain=v,
                locked_speed=v if test and gain else 1,
                regret=max(1, v) / (v if test and gain else 1),
            )
        )

    trials = jsonl(R / "strict_trials.jsonl")
    assert len(trials) == 108
    prompt = prepare()
    for r in trials:
        p = r["parent"]
        assert prompt(p, r["mode"]) == r["request"]["messages"][0]["content"]
        d = r.get("decision", {})
        add(
            p,
            r["mode"],
            r["rep"],
            "error" not in r and d["measure"],
            d.get("small") == "faster",
            d.get("large") == "faster",
        )
    for p in EARLY + LATE:
        add(p, "always", 0, True, True, True)
        add(p, "never", 0, False, False, False)
        if p in LATE:
            # nearest neighbour on two path register deltas, fixed early prefix
            def vec(q):
                x, y = rx(q)
                return [a[0] - b[0] for a, b in zip(y, x)]

            q = min(
                EARLY, key=lambda q: sum((x - y) ** 2 for x, y in zip(vec(q), vec(p)))
            )
            add(
                p,
                "nearest",
                0,
                *[ratio(q, ms, False) > 1 for ms in (MS, MS[:2], MS[2:])],
            )
    write_csv(R / "triage.csv", rows)
    for k in ("early", "late"):
        for mode in (
            "source",
            "compile",
            "history",
            "local",
            "nearest",
            "always",
            "never",
        ):
            rr = [r for r in rows if r["group"] == k and r["mode"] == mode]
            if rr:
                print(
                    k,
                    mode,
                    len(rr),
                    *[
                        sum(z[f] for z in rr)
                        for f in (
                            "correct_s",
                            "correct_l",
                            "buy",
                            "reject_win",
                            "miss5",
                            "accept_loss",
                        )
                    ],
                    round(gm(z["locked_speed"] for z in rr), 5),
                )
    print(
        "trials",
        Counter(z.get("error") for z in trials),
        sum(sum(dollars(x)) for x in trials),
        sum(x["end"] - x["start"] for x in trials),
    )
    side = []
    for z in jsonl(R / "overlap.jsonl"):
        p = z["parent"]
        r = z["model"]
        d = r["decision"]
        o = d["order"]
        c = z["builds"]
        a, b = arms(p, 0)
        known = o != "skip" and c[o]["cubin"] == db[b]["hash"]
        model = r["end"] - r["start"]
        cpu = max(v["end"] for v in c.values()) - min(v["start"] for v in c.values())
        side.append(
            dict(
                p=p,
                order=o,
                matched=int(known),
                small=int((d["small"] == "faster") == (ratio(p, MS[:2], True) > 1)),
                large=int((d["large"] == "faster") == (ratio(p, MS[2:], True) > 1)),
                seconds=z["end"] - z["begin"],
                api=model,
                pair=cpu,
                same_serial=model + cpu,
                demand_serial=model + (c[o]["seconds"] if o != "skip" else 0),
                overlap=max(
                    0,
                    min(r["end"], max(v["end"] for v in c.values()))
                    - max(r["start"], min(v["start"] for v in c.values())),
                ),
                tokens=sum(dollars(r)),
            )
        )
    write_csv(R / "overlap.csv", side)
    print(
        "overlap",
        Counter(x["order"] for x in side),
        {k: round(sum(x[k] for x in side), 3) for k in list(side[0])[2:]},
    )


if __name__ == "__main__":
    run()
