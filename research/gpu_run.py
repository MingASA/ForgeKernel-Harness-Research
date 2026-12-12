"""Package only locally vetted device images plus the frozen synthetic workload."""

import argparse
import io
import json
import re
import shlex
import subprocess
import tarfile
from pathlib import Path

from common import HERE, OUT, TASKS, digest, read_csv
from score import CACHE, functions


def plan_for(which, rows, seeds):
    archive = {
        (r["task"], int(r["archive"])): r
        for f in ("cubin.csv", "extra.csv")
        for r in read_csv(OUT / f)
    }
    groups = {}
    files = {}

    def add(k, name, sha, n):
        f = CACHE / sha / "device.cubin"
        src = (f.parent / "kernel.cu").read_text()
        reference = archive[(k, 42 if k == "down" else 29)]["sha256"]
        # Only these two checkpoint families share a verified preprocessing ABI.
        a, b = functions(sha), functions(reference)
        assert set(a) == set(b)
        assert all(
            a[s] == b[s] for s in b if not any(x in s for x in ("down_kernel", "k_mma", "k_wg"))
        )
        parent = (CACHE / archive[k, n]["sha256"] / "kernel.cu").read_text()
        assert src.split("torch::Tensor run(")[-1] == parent.split("torch::Tensor run(")[-1]
        if k == "down":
            mem = [int(x) for x in re.findall(r"down_kernel<\d+><<<grid, 256, (\d+), stream", src)]
            assert mem in [[62464, 68608], [66560, 80896]]
            assert "int grid = (R <= 768) ? sms * 3 : sms * 2;" in src
        else:
            assert "k_mma<<<528, 128, 28672" in src and "k_wg<<<528, 128, 37888" in src
            mem = [28672, 37888]
        image = f.read_bytes()
        h = digest(image)
        fn = h + ".cubin"
        files[fn] = image
        groups.setdefault(k, []).append(dict(name=name, source=sha, hash=h, file=fn, mem=mem))

    if which in ("pilot", "confirm"):
        for n in [40, 42, 43, 44, 45, 56, 57, 58]:
            add("down", f"d{n}", archive["down", n]["sha256"], n)
        for r in read_csv(OUT / "variants.csv"):
            add("down", r["name"], r["sha256"], int(r["parent"][1:]))
        for n in (29, 30, 31, 35, 37, 41):
            add("gate16", f"g{n}", archive["gate16", n]["sha256"], n)
    for r in rows:
        k = r["task"]
        n = int(r["parent_archive"])
        if not any(x["name"] == f"{k[0]}{n}" for x in groups.get(k, [])):
            add(k, f"{k[0]}{n}", archive[k, n]["sha256"], n)
        add(k, r["name"], r["sha256"], n)
    for k in groups:
        files[k + ".py"] = (TASKS[k] / "workload.py").read_bytes()
    for s in ["remote.sh", "bench.py"]:
        files[s] = (HERE / "gpu" / s).read_bytes()
    plan = dict(
        samples=11,
        calls=32,
        seeds=seeds,
        groups=groups,
        inputs={f: digest(b) for f, b in files.items() if not f.endswith(".cubin")},
    )
    files["plan.json"] = (json.dumps(plan, indent=2) + "\n").encode()
    return files


def run(files, host, label):
    root = OUT / "gpu" / label
    root.mkdir(parents=True, exist_ok=False)
    (root / "plan.json").write_bytes(files["plan.json"])
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        for f, b in files.items():
            item = tarfile.TarInfo(f)
            item.size = len(b)
            tar.addfile(item, io.BytesIO(b))
    cmd = """set -eu
d=$(mktemp -d /dev/shm/fk-evidence.XXXXXXXXXX)
trap 'rm -rf -- "$d"' EXIT
tar -xf - -C "$d"
bash "$d/remote.sh"
"""
    with (root / "raw.jsonl").open("wb") as raw, (root / "monitor.log").open("wb") as log:
        ret = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                host,
                "bash -c " + shlex.quote(cmd),
            ],
            input=stream.getvalue(),
            stdout=raw,
            stderr=log,
        )
    (root / "exit.txt").write_text(str(ret.returncode) + "\n")
    print(label, ret.returncode, (root / "monitor.log").read_text()[-500:])
    ret.check_returncode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("--host", default="gpu-H200-dev2-borrow")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--set", choices=["pilot", "confirm", "new"], default="pilot")
    p.add_argument("--rows", type=Path)
    a = p.parse_args()
    run(plan_for(a.set, read_csv(a.rows) if a.rows else [], a.seeds), a.host, a.label)
