"""Offline scoring. Language costs are current, GPU service is amortized replay."""

import itertools
import statistics as st
from collections import defaultdict

from arena import prompt
from common import OUT, jsonl, read_csv, write_csv
from panel import PARENTS, SEEDS, R, features, keymap, name, scores

train = scores(SEEDS[:1])
test = scores(SEEDS[1:])
initial = [name(p, "B") for p in PARENTS]
arms = list(set(train) - set(initial))
base = min(initial, key=train.get)
chosen = min(train, key=train.get)
meta = features()
wall = float(
    next(
        r["window_s"]
        for r in read_csv(R / "cost.csv")
        if r["label"] == "confirm" and r["task"] == "down"
    )
) / (34 * 3)
events = defaultdict(float)
for row in jsonl(OUT / "gpu/confirm/raw.jsonl"):
    if row["kind"] == "times" and row["seed"] == SEEDS[0]:
        events[row["name"]] += sum(row["raw"]) * 32 / 1e6


def winner(purchased):
    return min([*initial, *purchased], key=train.get)


def ratio(purchased):
    return test[base] / test[winner(purchased)]


def dollars(row):
    u = row.get("usage", {})
    return [
        u.get(k, 0)
        for k in ["input_tokens", "cache_read_input_tokens", "output_tokens"]
    ]


def score():
    print("reference", base, chosen, test[base], test[chosen], wall)
    rows = []
    for f in sorted((R / "arena").glob("*.jsonl")):
        sessions = jsonl(f)
        mode, rep = sessions[0]["mode"], sessions[0]["rep"]
        mapping = keymap(rep)
        purchased = []
        ends = []
        tokens = []
        sec = 0
        bad = 0
        cache = 0
        inp = 0
        out = 0
        thinking = 0
        for row in sessions:
            assert row["request"]["messages"][0]["content"] == prompt(
                rep, mode, row["before"]
            )
            assert row["before"] == [
                k for n in purchased for k, v in mapping.items() if v == n
            ]
            bad += int("error" in row)
            sec += row["seconds"]
            a, b, c = dollars(row)
            inp += a
            cache += b
            out += c
            thinking += (
                row.get("usage", {})
                .get("output_tokens_details", {})
                .get("thinking_tokens", 0)
            )
            for k in row["buy"]:
                purchased.append(mapping[k])
                ends.append(sec + wall * len(purchased))
                tokens.append(inp + cache + out)
        assert len(set(purchased)) == len(purchased) <= 4
        duration = sec + wall * len(purchased)
        record = dict(
            mode=mode,
            rep=rep,
            requests=len(sessions),
            bad=bad,
            uncached=inp,
            cache=cache,
            output=out,
            thinking=thinking,
            all_tokens=inp + cache + out,
            seconds=sec,
            replay_n=len(purchased),
            event_s=sum(events[n] for n in purchased),
            replay_wall=duration,
            order=" ".join(purchased),
            first_leader=int(
                bool(purchased) and purchased[0] in [name(40, a) for a in "SUX"]
            ),
            first_x=int(
                bool(purchased) and purchased[0] in [name(p, "X") for p in PARENTS]
            ),
            submission=winner(purchased),
            heldout=test[winner(purchased)],
            **{f"n{j}": ratio(purchased[:j]) for j in range(1, 5)},
            **{
                f"wall_{cap}": ratio([n for n, v in zip(purchased, ends) if v <= cap])
                for cap in (2, 3, 5, 30, 90)
            },
            **{
                f"tokens_{cap}": ratio(
                    [n for n, v in zip(purchased, tokens) if v <= cap]
                )
                for cap in (1000, 2000, 5000)
            },
            hit=int(winner(purchased) == chosen),
        )
        rows.append(record)
    write_csv(R / "games.csv", rows)
    summary = []

    def summarize(mode, rs):
        def avg(k):
            return st.mean(r[k] for r in rs)

        def geom(k):
            return st.geometric_mean(r[k] for r in rs)

        def total(k):
            return sum(r[k] for r in rs)

        return dict(
            mode=mode,
            games=len(rs),
            **{
                k: total(k)
                for k in [
                    "bad",
                    "requests",
                    "uncached",
                    "cache",
                    "output",
                    "thinking",
                    "all_tokens",
                    "first_leader",
                    "first_x",
                    "hit",
                ]
            },
            **{k: avg(k) for k in ["seconds", "replay_n", "event_s", "replay_wall"]},
            **{
                k: geom(k)
                for k in [
                    "n1",
                    "n2",
                    "n3",
                    "n4",
                    "wall_2",
                    "wall_3",
                    "wall_5",
                    "wall_30",
                    "wall_90",
                    "tokens_1000",
                    "tokens_2000",
                    "tokens_5000",
                ]
            },
        )

    for mode in sorted({r["mode"] for r in rows}):
        summary.append(summarize(mode, [r for r in rows if r["mode"] == mode]))
    write_csv(R / "games_summary.csv", summary)
    for r in summary:
        print(
            r["mode"],
            *(
                round(r[k], 4)
                for k in [
                    "bad",
                    "first_leader",
                    "first_x",
                    "hit",
                    "seconds",
                    "replay_n",
                    "n1",
                    "n2",
                    "n4",
                    "wall_3",
                    "wall_5",
                    "tokens_1000",
                ]
            ),
        )
    print(
        "totals",
        *(
            sum(z[k] for z in rows)
            for k in [
                "requests",
                "all_tokens",
                "output",
                "thinking",
                "replay_n",
                "seconds",
                "event_s",
            ]
        ),
        max(
            x["start"] + x["seconds"] for f in (R / "arena").glob("*") for x in jsonl(f)
        )
        - min(x["start"] for f in (R / "arena").glob("*") for x in jsonl(f)),
    )
    for m, n in [
        ("abs_adv", "abs"),
        ("delta_adv", "delta"),
        ("delta", "abs"),
        ("delta_adv", "abs_adv"),
    ]:

        def perf(t):
            return {r["rep"]: r["n4"] for r in rows if r["mode"] == t}

        x, y = perf(m), perf(n)
        if x and y:
            print(
                m,
                n,
                "wins/ties/losses",
                *[
                    sum((x[j] > y[j]) - (x[j] < y[j]) == v for j in x)
                    for v in (1, 0, -1)
                ],
            )


def controls():
    ordered = sorted(PARENTS, key=lambda p: train[name(p, "B")])

    def spill(p):
        return sum(f[1] for f in meta[name(p, "X")]["info"]) - sum(
            f[1] for f in meta[name(p, "B")]["info"]
        )

    def reg(p):
        return meta[name(p, "X")]["info"][0][0] - meta[name(p, "B")]["info"][0][0]

    rankings = dict(
        leader=[name(ordered[0], a) for a in "SUX"] + [name(ordered[1], "S")],
        direct=[name(p, "X") for p in ordered],
        unroll=[name(p, "U") for p in ordered],
        tune_best_two=[name(p, a) for p in ordered[:2] for a in "UX"],
        resource=[
            name(p, "X") for p in sorted(ordered, key=lambda p: (spill(p), reg(p)))
        ],
        reverse=[name(p, "X") for p in reversed(ordered)],
    )
    rows = []
    for n in (1, 2, 3, 4):
        random = st.geometric_mean(
            ratio(subset) for subset in itertools.combinations(arms, n)
        )
        randx = st.geometric_mean(
            ratio(subset) for subset in itertools.combinations(rankings["direct"], n)
        )
        rows.append(
            dict(
                n=n,
                seconds=n * wall,
                random=random,
                randomX=randx,
                **{k: ratio(v[:n]) for k, v in rankings.items()},
            )
        )
    write_csv(R / "controls.csv", rows)
    print("control n=4", rows[-1])


if __name__ == "__main__":
    score()
    controls()
