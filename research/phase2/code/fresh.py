"""Re-use the audited isolated runner. Consolidate launch-only alternatives by hash."""

import json
import sys
import time

import gpu_run
from atlas import R
from common import OUT, WORK, digest, read_csv


def focus():
    """Single predeclared validation batch covering both unroll spellings."""
    from hybrid import manifests

    db = manifests()
    rows = []
    for z in read_csv(R / "certificates.csv"):
        if z["small"] not in ["d29", "d30", "d32", "d40"]:
            continue
        assert z["matched"] == "1"
        rows.append(
            dict(
                task="down",
                parent_archive=int(z["p"]),
                name=z["small"] + "_mixed",
                sha256=z["sha"],
            )
        )
    assert len(rows) == 4
    for z in read_csv(R / "points.csv"):
        if z["task"] != "down" or z["value"] != "3":
            continue
        n = int(z["archive"])
        if n not in [29, 30, 32, 39, 40, 42, 44, 56]:
            continue
        explicit = json.loads((R / "spell_map.json").read_text())[str(n)][2]
        if n < 44:
            assert explicit == db[f"d{n}_u3"]["source"]
            rows.append(
                dict(task="down", parent_archive=n, name=f"d{n}_bare", sha256=z["sha"])
            )
        rows.append(
            dict(task="down", parent_archive=n, name=f"d{n}_explicit", sha256=explicit)
        )
    gpu_run.OUT = OUT
    return gpu_run.plan_for("new", rows, [370003, 380009, 390001])


def plan():
    gpu_run.OUT = OUT
    rows = []
    for r in read_csv(R / "points.csv"):
        k, n = r["task"], int(r["archive"])
        keep = {
            "down": [29, 30, 32, 33, 37, 39, 40, 42, 43, 44, 56, 57],
            "gate16": [29, 30, 31, 37, 41],
        }
        if n not in keep.get(k, []) or r["base"] == "1":
            continue
        if k == "down" and r["value"] == "2":
            continue
        rows.append(
            dict(
                task=k,
                parent_archive=n,
                name=f"{k[0]}{n}_u{r['value']}",
                sha256=r["sha"],
            )
        )
    files = gpu_run.plan_for("new", rows, [270011, 280027, 290021])
    p = json.loads(files["plan.json"])
    down = p["groups"]["down"]
    assert len(down) == 24
    for row in down.copy():
        src = (WORK / "build" / row["source"] / "kernel.cu").read_text()
        assert "idx = blockIdx.x; idx < tt; idx += gridDim.x" in src
        assert (
            src.split("idx = blockIdx.x; idx < tt; idx += gridDim.x")[1].count(
                "blockIdx.x"
            )
            == 0
        )
        for b in (132, 264, 396):
            down.append(dict(row, blocks=b, name=row["name"] + f"_b{b}"))
    before = b"396 if bm==8 else 264"
    assert files["bench.py"].count(before) == 1
    files["bench.py"] = files["bench.py"].replace(
        before, b'img.r.get("blocks",396 if bm==8 else 264)'
    )
    p["inputs"]["bench.py"] = digest(files["bench.py"])
    files["plan.json"] = (json.dumps(p, indent=2) + "\n").encode()
    return files


if __name__ == "__main__":
    files = focus() if "--focus" in sys.argv else plan()
    if "--run" in sys.argv:
        gpu_run.OUT = R
        label = "fresh-" + str(int(time.time()))
        begin = time.time()
        try:
            gpu_run.run(files, "gpu-H200-dev2-borrow", label)
        finally:
            (R / "gpu" / label / "elapsed.txt").write_text(
                str(time.time() - begin) + "\n"
            )
    else:
        (R / ("focus.json" if "--focus" in sys.argv else "planned.json")).write_bytes(
            files["plan.json"]
        )
        print("Planned", len(files), "files")
