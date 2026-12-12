"""Put the full H200 integration in a scratch copy. Leave the default card intact."""

import json
import sys

from common import HERE, OUT, TASKS, WORK, digest, read_csv, source
from gpu_run import run


def package(replicate=False):
    files = {
        "bench.py": (HERE / "gpu/full.py").read_bytes(),
        "down.py": (TASKS["down"] / "workload.py").read_bytes(),
        "remote.sh": (HERE / "gpu/remote.sh")
        .read_bytes()
        .replace(b"rw,size=2g", b"rw,exec,size=3g")
        .replace(b"-k 5 360", b"-k 5 520"),
    }
    path = HERE.parent / "src/forgekernel/card_template/eval/leaderboard.py"
    files["leaderboard.py"] = path.read_bytes().replace(
        b'CUDA_GENCODE = "-gencode=arch=compute_100a,code=sm_100a"',
        b'CUDA_GENCODE = "-gencode=arch=compute_90a,code=sm_90a"',
    )
    assert b'CUDA_GENCODE = "-gencode=arch=compute_90a' in files["leaderboard.py"]
    names = ["d40", "d42", "d42_u3", "d44", "d42_u3_scan", "d102"]
    seeds = [127081, 139133, 151019]
    if replicate:
        names = [
            "d40",
            "d43",
            "d44",
            "d43_u3",
            "long_down-21-retire-0",
            "repeat_down-21-retire-0",
            "d43_u3_scan",
            "d43_u3_rep",
            "d45",
            "d56",
            "d57",
            "d58",
            "repeat_down-38-retire-0",
        ]
        seeds = [220009, 230003, 240007]
        files["bench.py"] = b"\n".join(
            x for x in files["bench.py"].split(b"\n") if b'worker(["alias' not in x
        )
    sha = {
        r["name"]: r["sha256"]
        for f in (
            ("variants", "reviewed", "rep_checked") if replicate else ("variants", "reviewed")
        )
        for r in read_csv(OUT / (f + ".csv"))
    }
    for name in names:
        body = (
            WORK / "build" / sha[name] / "kernel.cu"
            if "_" in name
            else source(TASKS["down"], int(name[1:]))
        ).read_bytes()
        files[name + ".cu"] = body
    if not replicate:
        files["alias1.cu"] = files["alias2.cu"] = files["d42.cu"]
    files["plan.json"] = (
        json.dumps(
            dict(
                cases=names,
                seeds=seeds,
                samples=11,
                calls=32,
                inputs={k: digest(v) for k, v in files.items()},
            ),
            indent=2,
        )
        + "\n"
    ).encode()
    return files


if __name__ == "__main__":
    run(package("--replicate" in sys.argv), "gpu-H200-dev2-borrow", sys.argv[1])
