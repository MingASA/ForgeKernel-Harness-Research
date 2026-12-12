"""Disambiguate ordering and measure intent. No choice is implied by an example."""

import concurrent.futures as cf
import json
import random
import re
import time

from hybrid import EARLY, LATE, R, arms, manifests, reference
from live import MODEL, generate
from transfer2 import compact, render


def prepare():
    make = render()
    refs = reference()
    db = manifests()

    def vec(p):
        x, y = [compact(refs[db[n]["hash"]]) for n in arms(p, 0)]
        return [j[0] - i[0] for i, j in zip(x, y)]

    def prompt(p, mode):
        original = make(p, mode if mode != "local" else "history")
        q = original.split("Answer only JSON with fields order")[0]
        if mode == "local":
            lines = q.splitlines()
            assert len(lines[-6:]) == 6 and all(
                "speedup small" in line for line in lines[-6:]
            )
            nearest = min(
                range(6),
                key=lambda i: sum((a - b) ** 2 for a, b in zip(vec(p), vec(EARLY[i]))),
            )
            q = (
                "\n".join(
                    lines[:-6]
                    + [
                        "Closest previous example by per-path change in registers:",
                        lines[-6 + nearest],
                    ]
                )
                + "\n"
            )
        return (
            q
            + """Choose whether to spend one measurement on this change. Choose true if you expect overall improvement, false otherwise. Return ONLY one JSON object matching this schema, with no prose outside the object.
{"measure": boolean, "small": "faster" | "slower", "large": "faster" | "slower", "why": string of at most 40 words}"""
        )

    return prompt


def job(args):
    p, m, i, q = args
    req = dict(
        model=MODEL,
        max_tokens=768,
        thinking={"type": "disabled"},
        messages=[dict(role="user", content=q)],
    )
    item = dict(request=req, start=time.time(), parent=p, mode=m, rep=i)
    try:
        item.update(generate(req))
        j = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", item["answer"]))
        assert type(j["measure"]) is bool and all(
            j[k] in ("faster", "slower") for k in ("small", "large")
        )
        item["decision"] = j
    except Exception as exc:
        item["error"] = type(exc).__name__
    item["end"] = time.time()
    return item


if __name__ == "__main__":
    make = prepare()
    jobs = [
        (p, m, i, make(p, m))
        for p in EARLY + LATE
        for m in (["source", "compile"] + (["history", "local"] if p in LATE else []))
        for i in range(3)
    ]
    random.Random(51764).shuffle(jobs)
    with cf.ThreadPoolExecutor(4) as pool, (R / "strict_trials.jsonl").open("x") as f:
        for ft in cf.as_completed([pool.submit(job, t) for t in jobs]):
            f.write(json.dumps(ft.result()) + "\n")
            f.flush()
