"""Read the experiment archives without changing them or executing their code."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import TASKS, WORK, jsonl, write_csv

ROOT = Path(__file__).resolve().parent


def h(x):
    return hashlib.sha256(x.encode()).hexdigest()


def stamp(x):
    return datetime.fromisoformat(x).timestamp()


def signature(u):
    return (
        u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0),
        u.get("cache_read_input_tokens", 0),
    )


def classify(text):
    headings = {
        "Student": "student",
        "Diagnosis": "diagnose",
        "Patch step": "patch",
        "Mandatory M0": "audit",
        "Write one certified": "kb",
        "Recon": "recon",
        "Initial distillation": "distill",
    }
    for line in text.splitlines():
        if line.startswith("# "):
            for pattern, name in headings.items():
                if pattern in line:
                    return name
    if text.startswith("Continue the same native ForgeKernel Student"):
        return "student"
    return "unlabeled"


def student_feedback(text):
    hit = re.search(r"^- Your probe (\S+) (.*)$", text, re.MULTILINE)
    if hit:
        status = (
            "pass"
            if hit[2].startswith("returned PROBE PASS")
            else "missing"
            if "NO verdict" in hit[2]
            else "fail"
        )
        return status, hit[1]
    if "NO parseable result" in text:
        return "format", ""
    return "open", ""


def parse_trace(f):
    prompt = f.with_suffix(".prompt.txt")
    text = prompt.read_text() if prompt.exists() else ""
    task = classify(text)
    iteration = re.search(r"This is iteration (\d+)\.", text)
    turn = {
        "session": f.stem,
        "start": int(f.stem.split("-")[0]) / 1e9,
        "prompt": h(text) if text else "",
        "stage": task,
        "iter": int(iteration[1]) if iteration else None,
        "probe": "",
        "feedback": "",
        "inputs": [],
        "tools": [],
        "duration_ms": None,
        "api_ms": None,
        "status": "incomplete",
        "delivery": "",
        "cli_output": None,
        "last_timestamp": None,
    }
    if task == "student":
        turn["feedback"], turn["probe"] = student_feedback(text)
    elif task == "diagnose":
        turn["feedback"] = (
            "probe"
            if re.search(r"^## Verdict experiment \d+/", text, re.MULTILINE)
            else "open"
        )
    messages = set()
    calls = {}
    result = None
    for raw in f.open("rb"):
        if raw.startswith(b'{"type":"system"'):
            continue
        try:
            obj = json.loads(raw)
        except ValueError:
            continue
        kind = obj.get("type")
        msg = obj.get("message", {})
        if kind == "result":
            result = obj
            continue
        if kind not in ("assistant", "user"):
            continue
        t = stamp(obj["timestamp"]) if obj.get("timestamp") else None
        if t is not None:
            turn["last_timestamp"] = t
        if kind == "assistant" and msg.get("id") and msg["id"] not in messages:
            messages.add(msg["id"])
            sig = signature(msg.get("usage") or {})
            if sig[0] or sig[1]:
                turn["inputs"].append((t, *sig))
        for block in msg.get("content", []):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                inp = block.get("input") or {}
                tag = (
                    Path(inp.get("file_path", "")).name
                    if block.get("name") == "Read"
                    else ""
                )
                calls[block["id"]] = (block.get("name"), tag)
            elif block.get("type") == "tool_result":
                name, tag = calls.get(block.get("tool_use_id"), ("?", ""))
                content = block.get("content")
                if not isinstance(content, str):
                    content = json.dumps(content, sort_keys=True)
                if not block.get("is_error"):
                    turn["tools"].append((name, tag, h(content), len(content.encode())))
    if result is not None:
        r = result.get("result", "") or ""
        turn.update(
            duration_ms=result.get("duration_ms"),
            api_ms=result.get("duration_api_ms"),
            cli_output=(result.get("usage") or {}).get("output_tokens"),
        )
        probe = re.search(r"^\s*PROBE_REQUEST:\s*(\S+)", r, re.MULTILINE)
        decision = re.search(r"^\s*decision_id:\s*(\S+)", r, re.MULTILINE)
        if result.get("is_error"):
            turn["status"] = "error"
        elif probe:
            turn.update(status="probe", delivery=probe[1])
        elif re.search(r"^\s*EXHAUSTED:", r, re.MULTILINE):
            turn["status"] = "exhausted"
        elif decision and task == "student":
            turn.update(status="record", delivery=decision[1])
        else:
            turn["status"] = "other"
    return turn


def traces(k, p):
    files = sorted((p / "forge_archive/agent_turns").glob("*.jsonl"))
    fingerprint = h(
        "|".join(
            f"{x.name}:{x.stat().st_size}:{x.stat().st_mtime_ns}"
            for f in files
            for x in (f, f.with_suffix(".prompt.txt"))
            if x.exists()
        )
    )
    cache = WORK / f"costtrace-v1-{k}-{fingerprint[:12]}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    data = [parse_trace(f) for f in files]
    cache.parent.mkdir(exist_ok=True, parents=True)
    cache.write_text(json.dumps(data))
    return data


def usage(row):
    u = row["usage"]
    uncached, cached = signature(u)
    out = u.get("output_tokens", 0)
    think = (u.get("output_tokens_details") or {}).get("thinking_tokens", 0)
    t = datetime.fromisoformat(row["time_utc"])
    mul = 2 if t.weekday() < 5 and t.hour in (1, 2, 3, 6, 7, 8, 9) else 1
    cost = mul * (150 * uncached + 3 * cached + 600 * out)
    return Counter(
        requests=row.get("aggregates_requests", 1),
        uncached=uncached,
        cached=cached,
        output=out,
        thinking=think,
        nanodollars=cost,
    )


def assign(k, p, turns):
    # Streamed Claude records repeat usage on every content block. Match each
    # unique message's input/cache fingerprint once; clocks differ between hosts.
    look = defaultdict(list)
    for i, x in enumerate(turns):
        x["cost"] = Counter()
        for j, (t, a, b) in enumerate(x["inputs"]):
            if t is not None:
                look[a, b].append((t, i, j))
    paths = p / "logs"
    relay = jsonl(paths / "deepseek_forge_usage.jsonl")
    unmatched = Counter()
    used = set()
    mapping = []
    for n, r in sorted(enumerate(relay, 1), key=lambda nr: nr[1]["time_utc"]):
        if not r.get("usage"):
            continue
        when = stamp(r["time_utc"])
        options = sorted(
            (abs(t - when), i, j, t - when)
            for t, i, j in look[signature(r["usage"])]
            if -10 <= t - when <= 400 and (i, j) not in used
        )
        c = usage(r)
        if options:
            _, i, j, delta = options[0]
            used.add((i, j))
            turns[i]["cost"].update(c)
            session = turns[i]["session"]
        else:
            session = ""
            delta = None
            unmatched.update(c)
        mapping.append(
            dict(
                task=k,
                line=n,
                session=session,
                options=len(options),
                lag_s=round(delta, 3) if delta is not None else "",
                transport=r.get("transport_error") or "",
                **c,
            )
        )
    smoke = Counter()
    if (paths / "deepseek_anthropic.jsonl").exists():
        for r in jsonl(paths / "deepseek_anthropic.jsonl"):
            if r.get("usage"):
                smoke.update(usage(r))
    if (paths / "claude_smoke.jsonl").exists():
        for r in jsonl(paths / "claude_smoke.jsonl"):
            if r.get("type") == "result" and r.get("usage"):
                smoke.update(
                    usage(
                        {
                            "time_utc": "2026-12-03T16:57:00+00:00",
                            "usage": r["usage"],
                            "aggregates_requests": 2,
                        }
                    )
                )
    total = sum((x["cost"] for x in turns), Counter()) + unmatched + smoke
    ref = json.loads((p / "results/api_usage.json").read_text())
    for a, b in [
        ("requests", "requests_with_usage"),
        ("uncached", "uncached_input"),
        ("cached", "cached_input"),
        ("output", "output"),
        ("thinking", "thinking"),
    ]:
        assert total[a] == ref[b], (k, a, total[a], ref[b])
    assert abs(total["nanodollars"] / 1e9 - ref["estimated_usd"]) < 1e-7
    return mapping, unmatched, smoke


def role(x):
    return {"student": "student", "unlabeled": "unlabeled"}.get(x["stage"], "teacher")


def stats(items):
    a = sum((x["cost"] for x in items), Counter())
    return {
        "turns": len(items),
        "requests": a["requests"],
        "uncached": a["uncached"],
        "cached": a["cached"],
        "output": a["output"],
        "thinking": a["thinking"],
        "est_usd": round(a["nanodollars"] / 1e9, 6),
        "tool_bytes": sum(x.get("tool_bytes", 0) for x in items),
        "repeat_bytes": sum(x.get("repeat_bytes", 0) for x in items),
        "n_duration": sum(x.get("duration_ms") is not None for x in items),
        "observed_s": round(sum(x.get("duration_ms") or 0 for x in items) / 1000, 3),
    }


def attach(turns):
    for i, x in enumerate(turns):
        prev = turns[i - 1] if i else None
        seen = (
            {a[2] for a in prev["tools"] if a[0] in ("Bash", "Read")} if prev else set()
        )
        x["tool_bytes"] = sum(
            n for tool, _, _, n in x["tools"] if tool in ("Bash", "Read")
        )
        x["repeat_bytes"] = sum(
            n
            for tool, _, digest, n in x["tools"]
            if digest in seen and tool in ("Bash", "Read")
        )
        x["same_prompt"] = bool(
            prev and prev["prompt"] and prev["prompt"] == x["prompt"]
        )
        x["same_iter"] = bool(
            prev and x["iter"] is not None and x["iter"] == prev["iter"]
        )
        x["prev_probe"] = bool(
            prev
            and prev["status"] == "probe"
            and prev["stage"] == x["stage"]
            and (
                x["stage"] != "student"
                or (x["same_iter"] and x["probe"] == prev["delivery"])
            )
        )
        x["auxiliary"] = sum(
            1
            for a in x["tools"]
            if a[0] == "Read"
            and a[1]
            in (
                "milestone.md",
                "status.jsonl",
                "meta_status.jsonl",
                "POLICY.md",
                "kernel.cu",
            )
        )


def collect():
    allturns = {}
    requests = []
    roles = []
    stages = []
    rows = []
    for k, p in TASKS.items():
        turns = traces(k, p)
        attach(turns)
        allturns[k] = turns
        mapping, unmatched, smoke = assign(k, p, turns)
        requests.extend(mapping)
        for group in ("student", "teacher", "unlabeled"):
            subset = [x for x in turns if role(x) == group]
            roles.append(dict(task=k, role=group, **stats(subset)))
        for group, c in [("unmatched_relay", unmatched), ("external_smoke", smoke)]:
            roles.append(
                dict(task=k, role=group, **(stats([{"cost": c}]) | {"turns": 0}))
            )
        for a, b in sorted({(x["stage"], x["feedback"]) for x in turns}):
            stages.append(
                dict(
                    task=k,
                    stage=a,
                    feedback=b,
                    **stats(
                        [x for x in turns if x["stage"] == a and x["feedback"] == b]
                    ),
                )
            )
        for j, x in enumerate(turns):
            rows.append(
                dict(
                    task=k,
                    idx=j,
                    **{
                        key: x[key]
                        for key in (
                            "session",
                            "stage",
                            "iter",
                            "feedback",
                            "probe",
                            "status",
                            "delivery",
                            "duration_ms",
                            "api_ms",
                            "same_prompt",
                            "prev_probe",
                            "auxiliary",
                            "cli_output",
                        )
                    },
                    prompt_sha=x["prompt"],
                    **stats([x]),
                )
            )
    write_csv(ROOT / "roles.csv", roles)
    write_csv(ROOT / "stages.csv", stages)
    write_csv(ROOT / "sessions.csv", rows)
    write_csv(ROOT / "requests.csv", requests)
    return allturns


def subgroups(runs):
    """Chronological envelope cost only. Terminal statuses are outcome strata."""
    groups = []
    examples = []
    transitions = []
    for k, turns in runs.items():
        prior = {}
        for i, x in enumerate(turns):
            if x["stage"] != "student" or not x["prompt"]:
                continue
            key = (x["prompt"], x["iter"])
            if key in prior:
                j = prior[key]
                between = turns[j + 1 : i]
                transitions.append(
                    {
                        "task": k,
                        "prev": j,
                        "current": i,
                        "iteration": x["iter"],
                        "has_patch_or_kb": any(
                            t["stage"] in ("patch", "kb") for t in between
                        ),
                        "no_intervening_student_or_patch": all(
                            t["stage"] == "diagnose" for t in between
                        ),
                        "next_status": x["status"],
                        "output": x["cost"]["output"],
                    }
                )
            if x["status"] == "exhausted":
                prior[key] = i
    allturns = [x for xs in runs.values() for x in xs]
    for k, turns in [*runs.items(), ("total", allturns)]:
        for name, items in [
            ("all", turns),
            ("teacher", [x for x in turns if role(x) == "teacher"]),
            ("student", [x for x in turns if role(x) == "student"]),
            ("diagnose", [x for x in turns if x["stage"] == "diagnose"]),
            (
                "post_diagnose",
                [x for x in turns if x["stage"] == "diagnose" and x["prev_probe"]],
            ),
            (
                "post_student",
                [x for x in turns if x["stage"] == "student" and x["prev_probe"]],
            ),
            (
                "post_student_pass",
                [x for x in turns if x["prev_probe"] and x["feedback"] == "pass"],
            ),
            (
                "post_student_pass_to_record",
                [
                    x
                    for x in turns
                    if x["prev_probe"]
                    and x["feedback"] == "pass"
                    and x["status"] == "record"
                ],
            ),
            ("patch", [x for x in turns if x["stage"] == "patch"]),
            ("exhausted", [x for x in turns if x["status"] == "exhausted"]),
            ("failed_session", [x for x in turns if x["status"] == "error"]),
            ("incomplete_session", [x for x in turns if x["status"] == "incomplete"]),
        ]:
            groups.append(dict(task=k, subset=name, **stats(items)))
    for k, i, j, label in [
        ("down", 177, 181, "hybrid_teacher"),
        ("down", 182, 185, "hybrid_student"),
        ("down", 186, 189, "after_revert_through_patch"),
        ("down", 190, 195, "rebuild_through_exhausted"),
        ("gate8", 222, 224, "prefix_scan_teacher"),
        ("gate8", 225, 225, "prefix_scan_student"),
        ("gate16", 124, 129, "wfeed_teacher"),
        ("gate16", 130, 131, "wfeed_student"),
        ("gate16", 139, 143, "tail_teacher"),
        ("gate16", 144, 145, "tail_student"),
    ]:
        examples.append(
            dict(task=k, start=i, end=j, slice=label, **stats(runs[k][i : j + 1]))
        )
    write_csv(ROOT / "subgroups.csv", groups)
    write_csv(ROOT / "windows.csv", examples)
    write_csv(ROOT / "after_exhausted.csv", transitions)


if __name__ == "__main__":
    subgroups(collect())
