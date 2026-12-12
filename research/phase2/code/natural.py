"""Read existing same-job evidence, not new verdicts. Preserve failures and drift."""

import json
import re
import statistics as st
import subprocess
from collections import Counter

from atlas import R
from common import HERE, TASKS, digest, jsonl, operator, read_csv, source, write_csv


def collect():
    p = operator(TASKS["gate8"])
    expr = re.compile(
        r"(?:DATA |# )([\w-]+)\s+m8=\s*([\d.]+)\s+m128=\s*([\d.]+)\s+m1024=\s*([\d.]+)"
    )
    rows = []
    for f in sorted((p / ".jobs").glob("*/log.txt")):
        t = f.read_text(errors="replace")
        arms = expr.findall(t)
        if len(arms) < 2:
            continue
        for name, x, y, z in arms:
            rows.append(
                dict(
                    job=f.parent.name,
                    arm=name,
                    m8=float(x),
                    m128=float(y),
                    m1024=float(z),
                    gm=st.geometric_mean([float(x), float(y), float(z)]),
                    reported_fail=int("PROBE FAIL" in t),
                )
            )
    write_csv(R / "natural.csv", rows)
    print(
        "jobs, arms, with both controls",
        len(set(z["job"] for z in rows)),
        len(rows),
        sum(z["arm"] == "base2" for z in rows),
    )
    controls = []
    for n in [104, 67, 105, 68, 102, 66]:
        f = source(TASKS["gate8"], n)
        origin = json.loads((f.parent / "probe-source-origin.json").read_text())
        data = subprocess.check_output(
            ["git", "show", origin["base_commit"] + ":kernel.cu"],
            cwd=p.parents[1] / "ws",
        )
        assert digest(f.read_bytes()) == origin["sha256"]
        assert (
            str(
                origin["compiled_without_measurement"]
                if "compiled_without_measurement" in origin
                else False
            )
            == "False"
        )
        key, old, new = (
            ("Tiny", 4, 3)
            if n in [104, 67]
            else ("Small", 6, 5)
            if n in [105, 68]
            else ("Large", 4 if n == 102 else 5, 6)
        )
        changed = data.decode().replace(
            f"k{key}Stages = {old}", f"k{key}Stages = {new}"
        )
        arm = {"Tiny": "t3", "Small": "s5", "Large": "l6"}[key]
        window = {r["arm"]: r for r in rows if r["job"] == origin["job"]}
        speeds = {
            m: window["base"][m] / window[arm][m] for m in ["m8", "m128", "m1024", "gm"]
        }
        controls.append(
            dict(
                job=origin["job"],
                archive=n,
                base_sha=origin["base_commit"],
                source=origin["sha256"],
                arm=arm,
                old=old,
                new=new,
                only_depth=int(changed == f.read_text()),
                **speeds,
            )
        )
    print("matched", [(r["arm"], r["only_depth"], round(r["gm"], 4)) for r in controls])
    write_csv(R / "natural_checks.csv", controls)
    # Locate the exact visible sequences, without copying archived conversation content.
    tracked = {
        "gate8": [73, 74, 75, 81, 82, 83, 84, 85],
        "down": [18, 19, 20, 21, 37, 38, 39, 40],
    }
    records = []
    for z in read_csv(HERE / "handoff/sessions.csv"):
        k = z["task"]
        if (
            k not in tracked
            or z["stage"] != "student"
            or not z["iter"].isdigit()
            or int(z["iter"]) not in tracked[k]
        ):
            continue
        f = TASKS[k] / "forge_archive/agent_turns" / (z["session"] + ".jsonl")
        rows = jsonl(f)
        hist = jsonl(operator(TASKS[k]) / "student/status.jsonl")
        it = int(z["iter"])
        events = Counter(r["type"] for r in rows)
        matcher = re.compile(
            r"unroll|SASS|stage.depth|stage.count|\bt3\b|\bcombo\b|d019|d020|\bpar\b",
            re.I,
        )

        # line numbers count nonempty records, 1-indexed
        def hits(role):
            return " ".join(
                str(j)
                for j, r in enumerate(rows, 1)
                if r["type"] == role
                and matcher.search(str(r.get("message", {}).get("content", "")))
            )

        records.append(
            dict(
                **{
                    a: z[a]
                    for a in [
                        "task",
                        "iter",
                        "session",
                        "duration_ms",
                        "api_ms",
                        "uncached",
                        "cached",
                        "output",
                        "thinking",
                        "probe",
                    ]
                },
                sha=digest(f.read_bytes()),
                n_user=events["user"],
                n_assistant=events["assistant"],
                inputs=hits("user"),
                actions=hits("assistant"),
                iteration_verdict=hist[it]["verdict"],
                ms=hist[it]["device_median_ms"],
            )
        )
    write_csv(R / "trace_locations.csv", records)


if __name__ == "__main__":
    collect()
