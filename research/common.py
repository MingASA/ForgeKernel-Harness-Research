import csv
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("FK_DATA", HERE.parents[1] / "experiment")).resolve()
TASKS = {
    "down": DATA / "parallel/down-w4a8",
    "gate8": DATA,
    "gate16": DATA / "parallel/gate-up-w4a16",
}
OUT = HERE / "results"
WORK = HERE.parent / ".artifacts"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read_csv(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    rows = list(rows)
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def jsonl(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def operator(p):
    return next(p.glob("forge_archive/humm*/operators/humm*"))


def source(p, n):
    return p / f"forge_archive/candidates/{int(n):03d}/kernel.cu"
