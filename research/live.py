"""Paired, tool-free G5 patch proposals. No candidate outcomes enter this process."""

import argparse
import concurrent.futures
import datetime
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from common import HERE, OUT, TASKS, WORK, digest, operator

sys.path.insert(0, str(HERE.parent / "src"))
from forgekernel.loop.hypothesis import guidance

API = "https://api.deepseek.com/anthropic/v1/messages"
MODEL = "deepseek-flash"
CASES = [("down", 19, 22), ("down", 37, 41), ("gate16", 16, 23)]


def prefix(path, cutoff):
    # Deliberately stop reading before the target row. Even its base_sha is off limits.
    with path.open() as f:
        rows = [json.loads(next(f)) for _ in range(cutoff)]
    assert [r["iter"] for r in rows] == list(range(cutoff))
    return rows


def checkpoint(task, first, i):
    p = TASKS[task]
    op = operator(p)
    prior = prefix(op / "student/status.jsonl", i)
    history = prior[first:]
    assert history and all(
        r["reading_of"] is None and r["correctness"] and r["verdict"] == "KEEP" for r in history
    )
    sha = history[-1]["sha"]
    assert re.fullmatch("[0-9a-f]{40}", sha)
    data = subprocess.check_output(["git", "show", sha + ":kernel.cu"], cwd=op.parents[1] / "ws")
    for f in sorted((p / "forge_archive/agent_turns").glob("*.prompt.txt")):
        s = f.read_text()
        if f"This is iteration {i}." in s and "previous meta step ruled **G5" in s:
            break
    else:
        raise ValueError(i)
    note = next(x for x in s.splitlines() if x.startswith("- The previous meta step ruled **G5"))
    recipe = next(x for x in s.splitlines() if x.startswith("- A new KB recipe"))
    ctx = "\n".join(
        f"iter {r['iter']} device {r['device_median_ms']} ms: {r['change']}" for r in history[-3:]
    )
    output = dict(
        task=task,
        iteration=i,
        session=f.name,
        commit=sha,
        source=digest(data),
        last_status=i - 1,
        history=digest(ctx.encode()),
    )
    src = "\n".join(f"{n:04} {line}" for n, line in enumerate(data.decode().splitlines(), 1))
    common = f"""You are the Student in a ForgeKernel CUDA optimization loop on SM90a. Your workspace is the numbered kernel.cu below. Optimize the device-time geomean across M=8,128,1024. Keep the math, outputs, tile, launch, data layout, synchronization safety, buffers and precision. The environment has no NCU counters. No tools available in this patch turn. nvcc -O3 --use_fast_math -arch=sm_90a.
{src}
Most recent completed trials in this segment:
{ctx}
Driver context:
"""
    readings = [(r["iter"], r["device_median_ms"]) for r in history]
    assert not re.search(r"(/home/|/work/|sk-[A-Za-z0-9]{16,}|api[_-]?key)", common, re.I)
    return output, common, recipe + "\n" + note + "\n", guidance(note, readings, timing_only=True)


def seal(directory):
    directory.mkdir(parents=True, exist_ok=False)
    for task, first, stop in CASES:
        for i in range(first + 1, stop):
            info, common, standing, retired = checkpoint(task, first, i)
            for arm, note in [("standing", standing), ("retire", retired)]:
                prompt = (
                    common
                    + note
                    + """
Propose ONE next in-segment CUDA edit for evaluation. Give one sentence predicting the codegen effect, then literal replacement blocks for kernel.cu. Use the inclusive original line numbers. The new CUDA lines must have NO line-number prefixes. Do not output markdown or scripts. Each block starts and ends on its own lines, exactly:
REPLACE 123 127
<literal new CUDA lines>
END
Multiple disjoint blocks allowed. If no new edit is justified return EXHAUSTED and a reason instead. Do not invent measurements."""
                )
                case = f"{task}-{i:02}-{arm}"
                rec = dict(**info, case=case, prompt=prompt, sha256=digest(prompt.encode()))
                (directory / (case + ".json")).write_text(json.dumps(rec, ensure_ascii=False))


def generate(req):
    key = (Path.home() / ".config/humming-forge-baseline/deepseek.key").read_text().strip()
    request = urllib.request.Request(
        API,
        json.dumps(req).encode(),
        {"content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"},
    )
    with urllib.request.urlopen(request, timeout=285) as f:
        reply = json.load(f)
    assert reply["model"] == MODEL
    return dict(
        model=MODEL,
        stop=reply["stop_reason"],
        usage=reply["usage"],
        answer="\n".join(c["text"] for c in reply["content"] if c["type"] == "text"),
    )


def run(directory, dest, count, cap, jobs, mode="high"):
    dest.mkdir(parents=True, exist_ok=True)
    order = [(i, p) for i in range(count) for p in sorted(directory.glob("*.json"))]
    random.Random(241203).shuffle(order)

    def call(entry):
        i, p = entry
        info = json.loads(p.read_text())
        prompt = info.pop("prompt")
        assert digest(prompt.encode()) == info["sha256"]
        out = dest / (p.stem + f"-{i}.json")
        if out.exists():
            return
        request = {
            "model": MODEL,
            "max_tokens": cap,
            "thinking": {"type": "enabled", "budget_tokens": min(16000, cap - 1)},
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": prompt}],
        }
        if mode == "off":
            request["thinking"] = {"type": "disabled"}
            del request["output_config"]
        start = time.monotonic()
        rec = dict(
            **info,
            rep=i,
            cap=cap,
            mode=mode,
            started=datetime.datetime.now(datetime.UTC).isoformat(),
            errors=[],
        )
        for _ in range(2):
            try:
                rec.update(generate(request))
                break
            except (OSError, ValueError) as e:
                rec["errors"].append(str(e)[:150])
                time.sleep(3)
        rec["seconds"] = round(time.monotonic() - start, 3)
        out.write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n")
        print(
            p.stem,
            i,
            rec.get("stop"),
            rec.get("usage", {}).get("output_tokens"),
            rec["seconds"],
            flush=True,
        )

    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        list(pool.map(call, order))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["seal", "run"])
    parser.add_argument("--packet", type=Path, default=WORK / "packets")
    parser.add_argument("--dest", type=Path, default=OUT / "live")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--cap", type=int, default=6144)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--thinking", choices=["off", "high"], default="high")
    a = parser.parse_args()
    if a.mode == "seal":
        seal(a.packet)
    else:
        run(a.packet, a.dest, a.reps, a.cap, a.workers, a.thinking)
