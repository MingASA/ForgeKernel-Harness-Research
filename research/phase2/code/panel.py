"""A frozen intervention table. The model never sees archive ids, rank, or holdout."""

import concurrent.futures as cf
import json
import random
import statistics as st

from atlas import R, snapshot
from common import OUT, WORK, digest, read_csv
from elftools.elf.elffile import ELFFile

PARENTS = (40, 42, 43, 44, 56)
ACTIONS = "BUSX"
MS = (8, 128, 1024)
SEEDS = (91337, 100019, 113117)


def name(p, a):
    if a in "SX":
        if p == 43 and a == "S":
            return "long_down-21-retire-0"
        return f"d{p}_u{1 if a == 'S' else 3}_scan"
    if (a == "B") == (p < 44):
        return f"d{p}"
    return f"d{p}_u{1 if a == 'B' else 3}"


def aliases(rep):
    order = list(PARENTS)
    random.Random(rep + 5467221).shuffle(order)
    return dict(zip("ABCDE", order))


def keymap(rep):
    return {k + a: name(p, a) for k, p in aliases(rep).items() for a in ACTIONS}


def times(seeds):
    return {
        (r["name"], int(r["seed"]), int(r["m"])): float(r["us"])
        for r in read_csv(OUT / "measurements.csv")
        if r["label"] == "confirm" and r["ok"] == "True" and int(r["seed"]) in seeds
    }


def scores(seeds):
    table = times(seeds)
    return {
        name(p, a): st.geometric_mean(
            table[name(p, a), s, m] for s in seeds for m in MS
        )
        for p in PARENTS
        for a in ACTIONS
    }


def features():
    return json.loads((R / "features.json").read_text())


def prebuild():
    plan = json.loads((OUT / "gpu/confirm/plan.json").read_text())
    records = {r["name"]: r for r in plan["groups"]["down"]}

    def build_one(n):
        r = records[n]
        sha = r["source"]
        src = (
            WORK.parents[1]
            / "ForgeKernel-research/.artifacts/build"
            / sha
            / "kernel.cu"
        )
        assert digest(src.read_bytes()) == sha
        t = snapshot(sha, src.read_text())
        assert t["cubin"] == r["hash"], n
        with (WORK / "build" / sha / "device.cubin").open("rb") as f:
            elf = ELFFile(f)
            t["info"] = []
            for bm in [8, 24]:
                fn = next(k for k in t["entries"] if f"down_kernelILi{bm}E" in k)
                t["info"].append(
                    [
                        t["entries"][fn]["reg"],
                        t["entries"][fn]["spill"],
                        elf.get_section_by_name(".text." + fn).data_size,
                    ]
                )
        return n, t

    with cf.ThreadPoolExecutor(3) as e:
        data = dict(e.map(build_one, [name(p, a) for a in ACTIONS for p in PARENTS]))
    (R / "features.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    prebuild()
