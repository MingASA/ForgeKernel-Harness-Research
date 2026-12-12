"""Architecture-conditional parameters. CPU builds only. No host launch by this module."""

import collections
import concurrent.futures as cf
import json
import os
import re
import shutil
import time
from pathlib import Path

from common import OUT, TASKS, WORK, digest, read_csv, source, write_csv
from compile import CACHE, build
from score import functions
from short_loop import resources

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
S = WORK / "sources"
D = re.compile(
    r"(?m)^([ \t]*#pragma unroll)(?:[ \t]+(1))?(?=\n[ \t]*for \(int s = 0; s < ([23]); \+\+s\))"
)
H = re.compile(
    r"(?m)^([ \t]*#pragma unroll)(?=\n[ \t]*for \(int j = 0; j < 12; j\+\+\))"
)
A = re.compile(
    r"(?m)^((?:constexpr|const) int [^\n]*?\bk(?:Large)?Stages\s*=\s*)(\d+)\b"
)


def options(k, t):
    if k == "down":
        loc = list(D.finditer(t))
        if not loc or len({m[3] for m in loc}) != 1 or len({m[2] for m in loc}) != 1:
            return
        n = int(loc[0][3])
        for u in range(1, n + 1):
            yield (
                "stageU",
                u,
                D.sub(lambda m: m[1] + ("" if u == n else " " + str(u)), t),
            )
    if k == "gate16" and len(H.findall(t)) == 2:
        for u in (12, 4, 1):
            yield (
                "scanU",
                u,
                H.sub(lambda m: m[1] + ("" if u == 12 else " " + str(u)), t),
            )
    if k == "gate8" and len(A.findall(t)) == 1:
        old = int(A.search(t)[2])
        for u in sorted({old, 2, 4, 8 if old >= 8 else 4}):
            yield "ring", u, A.sub(lambda m: m[1] + str(u), t)
        if (
            "kSmallBM = 8, kSmallBK = 256, kSmallStages = 6;" in t
            and "ring_slot<STAGES>" in t
            and "kSmallSmem = SmemBytes(" in t
            and "kTinyBM" in t
        ):
            yield "smallPair", 256, t
            x = "kSmallBM = 8, kSmallBK = 256, kSmallStages = 6;"
            for bk, depth in [(128, 12), (512, 3)]:
                yield (
                    "smallPair",
                    bk,
                    t.replace(
                        x, f"kSmallBM = 8, kSmallBK = {bk}, kSmallStages = {depth};"
                    ),
                )


def index():
    meta = []
    requests = {}
    cache = {}
    for row in read_csv(OUT / "cubin.csv"):
        k, a = row["task"], int(row["archive"])
        src = source(TASKS[k], a).read_bytes()
        assert digest(src) == row["sha256"]
        cache[row["sha256"]] = row
        opts = list(options(k, src.decode()))
        if not opts:
            opts = [("none", 0, src.decode())]
        for axis, u, s in opts:
            sha = digest(s.encode())
            meta.append(
                dict(
                    task=k,
                    rd=int(row["round"]),
                    archive=a,
                    axis=axis,
                    value=u,
                    base=int(sha == row["sha256"]),
                    parent=row["sha256"],
                    sha=sha,
                )
            )
            requests[sha] = s
    return meta, requests, cache


def snapshot(sha, t, ref=None):
    local = CACHE / sha
    start = time.time()
    if ref:
        old = (
            Path(
                os.environ.get(
                    "FK_BASE_BUILDS",
                    WORK.parents[1] / "ForgeKernel-research/.artifacts/build",
                )
            )
            / sha
        )
        if (old / "device.cubin").exists() and not local.exists():
            assert digest((old / "device.cubin").read_bytes()) == ref["cubin"]
            assert (old / "kernel.cu").read_bytes() == t.encode()
            shutil.copytree(old, local)
    if ref and (local / "device.cubin").exists():
        assert digest((local / "device.cubin").read_bytes()) == ref["cubin"]
        meta = dict(sha256=sha, rc=0, seconds=0, cubin=ref["cubin"])
    else:
        path = S / (sha + ".cu")
        path.write_text(t)
        meta = build(path)
        if ref:
            assert meta["cubin"] == ref["cubin"]
    reg = resources(meta) if meta["rc"] == 0 else {}
    fns = functions(sha) if reg else {}
    return dict(
        sha=sha,
        rc=meta["rc"],
        seconds=meta["seconds"],
        begin=start,
        end=time.time(),
        cubin=meta["cubin"],
        entries={
            k: dict(reg=r, spill=b, text=fns.get(".text." + k))
            for k, (r, b) in reg.items()
        },
        status="cached" if meta["seconds"] == 0 else "compiled",
        log=(local / "build.log").read_text()[:450] if meta["rc"] else "",
    )


def generate():
    R.mkdir(parents=True, exist_ok=True)
    S.mkdir(parents=True, exist_ok=True)
    meta, requests, cache = index()
    write_csv(R / "points.csv", meta)
    out = R / "builds.jsonl"
    done = (
        {json.loads(line)["sha"] for line in out.read_text().splitlines()}
        if out.exists()
        else set()
    )
    todo = [s for s in requests if s not in done]
    print(
        len(meta),
        len(requests),
        len(todo),
        collections.Counter(x["axis"] for x in meta),
        flush=True,
    )
    with (
        cf.ThreadPoolExecutor(int(os.environ.get("FK_WORKERS", 5))) as pool,
        out.open("a") as f,
    ):
        jobs = [
            pool.submit(snapshot, s, requests[s], cache.get(s))
            for s in sorted(todo, key=lambda s: s not in cache)
        ]
        for n, j in enumerate(cf.as_completed(jobs)):
            f.write(json.dumps(j.result()) + "\n")
            f.flush()
            if n % 50 == 0:
                print(n, time.time(), flush=True)


if __name__ == "__main__":
    generate()
