"""Compile path-specific rollout. Certify text matching separately from latency estimates."""

import concurrent.futures as cf
import json
import re

from atlas import D as ORIGINAL
from atlas import R, S, snapshot
from common import OUT, WORK, digest
from panel import PARENTS, name

D = re.compile(ORIGINAL.pattern.replace("(1)", "([13])"))
EARLY = [29, 30, 32, 33, 37, 39]
LATE = [40, 42, 43, 44, 56, 57]


def arms(p, scan):
    if scan:
        return name(p, "S"), name(p, "X")
    return (f"d{p}", f"d{p}_u3") if p < 44 else (f"d{p}_u1", f"d{p}")


def manifests():
    return {
        r["name"]: r
        for k in ["transfer", "confirm"]
        for r in json.loads((OUT / f"gpu/{k}/plan.json").read_text())["groups"]["down"]
    }


def make(j):
    p, scan, invert = j
    a, b = arms(p, scan)
    if invert:
        a, b = b, a
    db = manifests()
    sa, sb = [db[n]["source"] for n in [a, b]]

    def get(sha):
        root = WORK / "build" / sha
        if not root.exists():
            root = WORK.parents[1] / "ForgeKernel-research/.artifacts/build" / sha
        src = (root / "kernel.cu").read_text()
        assert digest(src.encode()) == sha
        return src

    x, y = get(sa), get(sb)

    def body(t):
        return D.sub(lambda m: m[1], t)

    assert body(x) == body(y) and x != y and len(D.findall(x)) == 1
    assert D.search(x)[3] == "3"
    suffix = " (BM == 8 ? " + ("3 : 1)" if invert else "1 : 3)")
    src = D.sub(lambda m: m[1] + suffix, x)
    t = snapshot(digest(src.encode()), src)
    t.update(p=p, scan=scan, small=a, large=b)
    return t


def run():
    S.mkdir(exist_ok=True, parents=True)
    jobs = [
        (p, sc, i)
        for sc in [0, 1]
        for p in (PARENTS if sc else EARLY + LATE)
        for i in [False, True]
    ]
    with cf.ThreadPoolExecutor(3) as pool, (R / "hybrid.jsonl").open("x") as f:
        for r in pool.map(make, jobs):
            f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    run()


def reference():
    from common import jsonl
    from panel import features

    refs = {
        z["cubin"]: z
        for z in [*jsonl(R / "builds.jsonl"), *features().values()]
        if z["rc"] == 0
    }
    missing = R / "path_refs.jsonl"
    if missing.exists():
        refs.update({r["cubin"]: r for r in jsonl(missing)})
    db = manifests()
    for z in jsonl(R / "hybrid.jsonl"):
        for key in ("small", "large"):
            target = db[z[key]]
            if target["hash"] in refs:
                continue
            path = (
                WORK.parents[1]
                / "ForgeKernel-research/.artifacts/build"
                / target["source"]
                / "kernel.cu"
            )
            assert digest(path.read_bytes()) == target["source"]
            new = snapshot(target["source"], path.read_text())
            assert new["cubin"] == target["hash"]
            refs[target["hash"]] = new
            with missing.open("a") as out:
                out.write(json.dumps(new) + "\n")
    return refs
