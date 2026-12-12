"""Verify archived inputs, sealed prompt identity, edits and GPU plans. No model or GPU."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import summary
from challenge import options
from common import OUT, TASKS, digest, read_csv, source
from edits import apply
from live import seal
from replicate import seal_again
from scope import make


def verify():
    with TemporaryDirectory() as d:
        root = Path(d)
        import replicate
        import scope

        replicate.WORK = scope.WORK = root
        seal(root / "packets")
        seal_again(root / "replicate_packets")
        make(root / "scope_packets")
        scores = read_csv(OUT / "scores.csv")
        assert Counter(r["mode"] for r in scores) == dict(
            live=44, off=44, long=22, repeat=33, scope=18
        )
        assert len({(r["mode"], r["case"]) for r in scores}) == len(scores)
        parents = {
            r["sha256"]: source(TASKS[r["task"]], r["archive"])
            for f in ("cubin", "extra")
            for r in read_csv(OUT / (f + ".csv"))
        }
        pool = set(parents)
        for row in scores:
            mode = row["mode"]
            record = json.loads((OUT / mode / (row["case"] + ".json")).read_text())
            folder = {"repeat": "replicate_packets", "scope": "scope_packets"}.get(mode, "packets")
            packet = json.loads((root / folder / (record["case"] + ".json")).read_text())
            assert digest(packet.pop("prompt").encode()) == record["sha256"]
            assert record["last_status"] + 1 == record["iteration"] == int(row["i"])
            assert all(record[k] == v for k, v in packet.items())
            assert record["model"] == "deepseek-flash" and record["source"] == row["parent"]
            if row["sha"]:
                proposal = apply(parents[row["parent"]].read_text(), record["answer"])
                assert digest(proposal.encode()) == row["sha"]
                pool.add(row["sha"])
        for folder in ("long", "repeat"):
            obs = json.loads((OUT / folder / "down-21-retire-0.json").read_text())
            variants = options(parents[obs["source"]].read_text(), obs)
            n = "d43_u3_scan" if folder == "long" else "d43_u3_rep"
            assert digest(variants["both"].encode()) == next(
                r["sha256"] for r in read_csv(OUT / "rep_checked.csv") if r["name"] == n
            )
    for file in ("variants", "reviewed", "rep_checked", "transfer", "scope_checked"):
        pool.update(x["sha256"] for x in read_csv(OUT / (file + ".csv")))
    index = {
        r.get("sha256", r.get("sha")): r["cubin"]
        for file in ("cubin", "extra", "variants", "scores", "emitted")
        for r in read_csv(OUT / (file + ".csv"))
        if r["cubin"]
    }
    for plan in sorted((OUT / "gpu").glob("*/plan.json")):
        data = json.loads(plan.read_text())
        for group in data.get("groups", {}).values():
            for obj in group:
                assert obj["source"] in pool
                assert index[obj["source"]] == obj["hash"]
        for k, v in data["inputs"].items():
            if k.endswith(".cu"):
                assert v in pool
    print(
        "Verified identity of 161 generation records and all scored edits, GPU source IDs and cubin hashes"
    )
    summary.main()


if __name__ == "__main__":
    verify()
