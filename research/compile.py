"""CPU-only SM90a device build. Never import or execute any archived program."""

import concurrent.futures
import os
import re
import subprocess
import time
from pathlib import Path

from common import HERE, OUT, TASKS, WORK, digest, read_csv, source, write_csv

NVCC = Path(os.environ.get("NVCC", WORK / "cuda/bin/nvcc")).resolve()
HEADERS = HERE / "headers"
FLAGS = ["-std=c++17", "-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"]
CACHE = WORK / "build"


def build(path):
    data = path.read_bytes()
    root = CACHE / digest(data)
    root.mkdir(exist_ok=True, parents=True)
    (root / "kernel.cu").write_bytes(data)
    extra = re.findall(rb"^// fk-cuda-cflags: (.*)", data, re.M)
    if set(extra) - {b"-std=c++17", b"-O3", b"-lineinfo"}:
        raise ValueError(extra)
    flags = FLAGS + (["-lineinfo"] if b"-lineinfo" in extra else [])
    cmd = [
        str(NVCC),
        "-I",
        str(HEADERS),
        *flags,
        "-Xptxas=-v",
        "--cubin",
        "kernel.cu",
        "-o",
        "device.cubin",
    ]
    start = time.monotonic()
    ret = subprocess.run(cmd, cwd=root, capture_output=True, timeout=120)
    elapsed = time.monotonic() - start
    (root / "build.log").write_bytes(ret.stderr)
    img = (root / "device.cubin").read_bytes() if not ret.returncode else b""
    regs = re.findall(rb"Used (\d+) registers", ret.stderr)
    return dict(
        sha256=digest(data),
        cubin=digest(img) if img else "",
        size=len(img),
        regs=" ".join(str(n, "ascii") for n in regs),
        seconds=round(elapsed, 3),
        rc=ret.returncode,
    )


def main():
    tasks = [
        (key, row["round"], row["archive_round"], source(p, row["archive_round"]))
        for key, p in TASKS.items()
        for row in read_csv(p / "results/candidate_shapes.csv")
        if row["m"] == "8"
    ]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = []
        for (key, rd, n, path), r in zip(tasks, pool.map(build, [t[-1] for t in tasks])):
            results.append(dict(task=key, round=rd, archive=n, **r))
            if r["rc"]:
                print(key, n, (CACHE / r["sha256"] / "build.log").read_text()[:260], flush=True)
            if len(results) % 25 == 0:
                print(len(results), "done", flush=True)
    write_csv(OUT / "cubin.csv", results)


if __name__ == "__main__":
    main()
