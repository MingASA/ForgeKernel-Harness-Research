"""Test evidence-conditioned triage. Only earlier observations can enter the prompt."""

import concurrent.futures as cf
import json
import random
from statistics import geometric_mean as gm

from common import jsonl
from effects import read_table
from hybrid import EARLY, LATE, R, arms, manifests, reference
from overlap import decide
from panel import MS


def compact(meta):
    return [
        [v["reg"], v["spill"]]
        for bm in [8, 24]
        for k, v in meta["entries"].items()
        if f"down_kernelILi{bm}E" in k
    ]


def render():
    records = {r["parent"]: r for r in jsonl(R / "overlap.jsonl")}
    db = manifests()
    refs = reference()
    table = read_table()

    def resources(p):
        return [compact(refs[db[n]["hash"]]) for n in arms(p, 0)]

    def support(p):
        x, y = resources(p)
        a, b = arms(p, 0)
        assert p in EARLY

        def speed(ms):
            return round(
                gm(
                    table["transfer", a, 160001, m] / table["transfer", b, 160001, m]
                    for m in ms
                ),
                3,
            )

        return f"{x} -> {y}, speedup small {speed(MS[:2])}, large {speed(MS[2:])}"

    def prompt(p, mode):
        r = records[p]
        # The measured action spelling is fixed by the caller. No performance from this action enters the prompt.
        choice = "three" if p < 44 else "bare"
        target = db[arms(p, 0)[1]]
        assert r["builds"][choice]["cubin"] == target["hash"]
        q = r["model"]["request"]["messages"][0]["content"]
        prefix = (
            "You tune an H200 CUDA MoE W4A8 down kernel with 256-thread CTAs. Consider exactly one change, replacing the stage-loop pragma with "
            + ("#pragma unroll 3" if choice == "three" else "#pragma unroll")
            + ". "
        )
        prefix += "For M=8/128 (small BM8) and M=1024 (large BM24), predict faster or slower than the current version. Minimize geometric mean latency over all three shapes. "
        q = prefix + q[q.index("Current microseconds") : q.index("Answer only JSON")]
        if mode != "source":
            x, y = resources(p)
            q += f"\nCompiled before -> after, [[small registers, spill bytes], [large registers, spill bytes]] {x} -> {y}.\n"
        if mode == "history":
            assert p in LATE
            q += (
                "Earlier different implementations, same family. A speedup above 1 means faster.\n"
                + "\n".join(support(x) for x in EARLY)
                + "\n"
            )
        return (
            q
            + f"Answer only JSON with fields order ({choice} to test if you expect overall improvement or skip otherwise), small (faster/slower), large (faster/slower), and why (at most 40 words)."
        )

    return prompt


def run():
    prompt = render()
    tasks = [
        (p, m, i)
        for i in range(3)
        for p in EARLY + LATE
        for m in (["source", "compile"] + (["history"] if p in LATE else []))
    ]
    random.Random(51763).shuffle(tasks)

    def job(task):
        p, m, i = task
        item = decide(prompt(p, m))
        if item.get("decision", {}).get("order") not in (
            "skip",
            "three" if p < 44 else "bare",
        ):
            item["error"] = "illegal"
        item.update(parent=p, mode=m, rep=i)
        return item

    with cf.ThreadPoolExecutor(4) as pool, (R / "transfer_trials.jsonl").open("x") as f:
        for ft in cf.as_completed([pool.submit(job, t) for t in tasks]):
            f.write(json.dumps(ft.result()) + "\n")
            f.flush()


if __name__ == "__main__":
    run()
