"""Join status, model turn costs, corrected rounds and actual patch evidence."""

import json
import re
import subprocess
import sys
from collections import Counter

from common import (
    HERE,
    OUT,
    TASKS,
    digest,
    jsonl,
    operator,
    read_csv,
    source,
    write_csv,
)

sys.path.insert(0, str(HERE.parent / "src"))
from forgekernel.inner.trajectory import load_records
from forgekernel.loop.parse import detect_plateau
from forgekernel.loop.trial_evidence import confirmed_patch_ratios


def check_patch(op):
    status = jsonl(op / "student/status.jsonl")[:59]
    events = {r["sha"]: r for r in jsonl(op / "paired_verdict.jsonl") if r["iter"] in (54, 56, 58)}

    def records(lo, hi):
        return [
            (r["iter"], r["sha"], r["vs_ref_device"])
            for r in status[lo:hi]
            if r["correctness"] and r["verdict"] == "KEEP" and r["vs_ref_device"]
        ]

    # The same maxima, including re-used gate rows, since resuming this process.
    p, q = records(51, 55), records(55, 59)
    assert [max(x[-1] for x in a) for a in (p, q)] == [1.4554, 1.4551]
    ans = confirmed_patch_ratios(
        p, q, events, cluster="local", window="device", target=1.45, max_spread=0.05
    )
    assert ans and ans[2] == status[54]["sha"] and ans[3] == status[58]["sha"]
    assert ans[1] > ans[0] * 1.015
    return dict(log_line=914, before=p, after=q, confirmed=ans)


def main():
    bins = read_csv(OUT / "cubin.csv")
    sessions = read_csv(HERE / "handoff/sessions.csv")
    summary = {}
    collisions = []
    for k, d in TASKS.items():
        op = operator(d)
        log = (op.parents[1] / "run.log").read_text()
        status = jsonl(op / "student/status.jsonl")
        rounds = {
            x["archive_round"]: x
            for x in read_csv(d / "results/candidate_shapes.csv")
            if x["m"] == "8"
        }
        images = {}
        scans = []
        for r in [row for row in bins if row["task"] == k]:
            assert r["rc"] == "0" and r["round"] == rounds[r["archive"]]["round"]
            src = source(d, r["archive"]).read_bytes()
            assert r["sha256"] == digest(src)
            if b"__shfl_up_sync" in src:
                scans.append([r["round"], r["archive"]])
            prev = images.setdefault(r["cubin"], r)
            if prev != r:
                prior = source(d, prev["archive"]).read_bytes()

                def host(t):
                    return t.partition(b"torch::Tensor run(")[2]

                collisions.append(
                    dict(
                        task=k,
                        round=r["round"],
                        archive=r["archive"],
                        first=prev["archive"],
                        same_source=src == prior,
                        same_run=bool(host(src)) and host(src) == host(prior),
                        status=rounds[r["archive"]]["status"],
                    )
                )
        summary[k] = dict(
            rounds=len(rounds),
            unique_images=len(images),
            statuses=Counter(r["status"] for r in rounds.values()),
            student_rows=len(status),
            reused=sum(x["reading_of"] is not None for x in status),
            stops=Counter(re.findall("inner loop stopped: (\\w+)", log)),
            diagnoses=Counter(re.findall("meta: diagnosed -> (\\S+)", log)),
        )
        if k == "down":
            summary[k]["first_shfl_up_sync"] = scans[:1]
            summary[k]["paired_review"] = check_patch(op)
            evidence = []
            for i in (18, 19, 20, 21, 22, 37, 38, 39, 40):
                row = status[i]
                ab = [
                    s
                    for s in sessions
                    if s["task"] == k and s["iter"] == str(i) and s["stage"] == "student"
                ]
                s = ab[-1]
                ar = next(
                    t
                    for t in bins
                    if t["task"] == k
                    and t["archive"]
                    == str(
                        {18: 40, 19: 42, 20: 43, 21: 44, 22: 45, 37: 56, 38: 57, 39: 56, 40: 58}[i]
                    )
                )
                assert (
                    subprocess.check_output(
                        ["git", "show", row["sha"] + ":kernel.cu"], cwd=op.parents[1] / "ws"
                    )
                    == source(d, ar["archive"]).read_bytes()
                )
                note = (
                    d / "forge_archive/agent_turns" / (s["session"] + ".prompt.txt")
                ).read_text()
                directive = next(
                    (
                        x
                        for x in note.splitlines()
                        if x.startswith("- The previous meta step ruled **G5")
                    ),
                    "",
                )
                evidence.append(
                    dict(
                        iter=i,
                        archive=ar["archive"],
                        first_round=ar["round"],
                        session=s["session"],
                        seconds=s["observed_s"],
                        output=s["output"],
                        prompt_sha=s["prompt_sha"],
                        directive_sha=digest(directive.encode()) if directive else "",
                        sha=row["sha"],
                        device_ms=row["device_median_ms"],
                        cubin=ar["cubin"],
                        decision=row["decision_id"],
                        change=row["change"],
                    )
                )
            write_csv(OUT / "down.csv", evidence)
        if k == "gate16":
            rows = load_records(op / "student/status.jsonl")[25:29]
            assert detect_plateau(rows, gate_window="device")
            assert not detect_plateau(
                [x for x in rows if x.reading_of is None], gate_window="device"
            )
    write_csv(OUT / "collisions.csv", collisions)
    (OUT / "history.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
