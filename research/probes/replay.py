"""Gate16 chronological, conditional one-probe replay using only archived text.

Run from repository root after research/compile.py. No archived program imported.
"""

from __future__ import annotations

import ast
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import median

from policy import choose

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import TASKS, WORK, digest, jsonl, operator, read_csv, write_csv

P = TASKS["gate16"]
OP = operator(P)
WS = OP.parents[1] / "ws"
MODE = re.compile(r"cmd:python3 notes/probe_g(\d+)\.py")


def git(*args):
    return subprocess.check_output(["git", "-C", str(WS), *args])


@lru_cache
def paths(body: bytes):
    """Diagnostic fingerprints. Unknown binary/builds are never matched."""
    sha = digest(body)
    image = WORK / "build" / sha / "device.cubin"
    if image.is_file():
        elf = image.read_bytes()
    else:
        # Source aliases omitted by the official candidate count must be compiled
        # from their actual commit, never inferred from a later lookup table.
        from compile import FLAGS, HEADERS, NVCC

        assert b"fk-cuda-cflags" not in body
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            f = Path(folder)
            (f / "kernel.cu").write_bytes(body)
            subprocess.run(
                [
                    str(NVCC),
                    "-I",
                    str(HEADERS),
                    *FLAGS,
                    "-Xptxas=-v",
                    "--cubin",
                    "kernel.cu",
                    "-o",
                    "device.cubin",
                ],
                cwd=f,
                check=True,
                capture_output=True,
                timeout=120,
            )
            elf = (f / "device.cubin").read_bytes()
    src = body.decode()
    if "if (M * 6 <= 2464)" not in src:
        return {}
    # Simple ELF64-LE section lookup, checking for ambiguity and relocations.
    assert elf[:6] == b"\x7fELF\x02\x01"
    offset = struct.unpack_from("<Q", elf, 40)[0]
    size, count, strings = struct.unpack_from("<HHH", elf, 58)
    sections = [
        struct.unpack_from("<IIQQQQ", elf, offset + i * size) for i in range(count)
    ]
    string_table = sections[strings][4]
    code = {}
    for name, _, _, _, start, length in sections:
        symbol = elf[string_table + name :].split(b"\0", 1)[0].decode()
        if symbol.startswith((".rela.text.", ".rel.text.")) and length:
            return {}
        if symbol.startswith(".text."):
            code[symbol] = digest(elf[start : start + length])
    if len(code) != 4:
        return {}
    host = src[src.index("torch::Tensor run(") :]
    pre = [(s, h) for s, h in code.items() if "transform" in s]
    assert len(pre) == 2
    out = {}
    for kernel in ("k_mma", "k_wg"):
        (main,) = [(s, h) for s, h in code.items() if kernel in s]
        out[kernel] = digest(json.dumps([host, sorted(pre), main]).encode())
    return out


def ratio_rows(log):
    for m, seed, line in re.findall(
        r"^# time m(\d+)/random-(\d+): (.*)$", log, re.MULTILINE
    ):
        timing, ratios = line.split("  ratio ", 1)
        arms = dict(re.findall(r"(\w+) ([.\d]+)", timing))
        assert next(iter(arms)) == "base"
        ratios = list(map(float, re.findall(r"\d+\.\d+", ratios)))
        assert len(ratios) + 1 == len(arms)
        for arm, ratio in zip(arms, [1.0, *ratios]):
            assert abs(float(arms["base"]) / float(arms[arm]) - ratio) < 0.005
            yield int(m), int(seed), arm, ratio


def seed_one_contracts(log):
    """Reproduce eligibility without using any random-3 outcome."""
    seed = None
    n_ok = n_bad = 0
    for line in log.splitlines():
        group = re.match(r"^# m\d+/random-([13])", line)
        if group:
            seed = int(group[1])
        if line.startswith("PROBE "):
            assert seed is not None
            if seed == 1:
                n_ok += line.startswith("PROBE PASS")
                n_bad += line.startswith("PROBE FAIL")
    return n_ok, n_bad


def collect():
    jobs = [
        j for j in read_csv(P / "results/gpu_jobs.csv") if MODE.fullmatch(j["mode"])
    ]
    commits = (
        git(
            "log",
            "--all",
            "--reverse",
            "--format=%H %s",
            "--grep=^probe: notes/probe_g",
        )
        .decode()
        .splitlines()
    )
    assert len(jobs) == len(commits) == 17
    ledger = {
        (r["job"], r["source"]): r["round"]
        for r in jsonl(P / "forge_archive/candidate_rounds.jsonl")
        if r["event"] == "smoke"
    }
    originals = {
        digest(f.read_bytes()): int(f.parent.name)
        for f in P.glob("forge_archive/candidates/*/kernel.cu")
    }
    history, builds, cases, tasks = [], [], [], []
    used, containers = {}, {}
    for j, line in zip(jobs, commits):
        sha, probe = line.split(" probe: ")
        job = j["job"]
        assert j["mode"].endswith(probe)
        g = int(MODE.fullmatch(j["mode"])[1])
        log = (OP / ".jobs" / job / "log.txt").read_text()
        container = re.search(r"hostname:\s+(\w+)", log)[1]
        node = containers.setdefault(container, len(containers) + 1)
        assert "2.9.1+cu130 CUDA=13.0" in log
        elapsed = re.search(r"# probe wall ([.\d]+)s", log)
        fail = log.count("PROBE FAIL")
        passed = log.count("PROBE PASS")
        n_ok, n_bad = seed_one_contracts(log)
        accepted = n_ok > 0 and n_bad == 0
        assert accepted == (passed > 0 and not fail and bool(elapsed))
        history.append(
            {
                "g": g,
                "job": job,
                "container": node,
                "commit": sha,
                "r1_passed": n_ok,
                "r1_failed": n_bad,
                "passed": passed,
                "failed": fail,
                "probe_wall_s": elapsed[1] if elapsed else "",
                "eligible": accepted,
            }
        )
        if not elapsed:
            assert "timing invalid" in log
            continue
        build = {a: float(t) for a, t in re.findall(r"built (\w+) in ([.\d]+)s", log)}
        # The submission commit is the only source for the order and names.
        script = ast.parse(git("show", f"{sha}:{probe}"))
        values = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in script.body
            if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in ("MODULES", "CERTIFIED")
        }
        modules = dict(values["MODULES"])
        assert list(modules) == list(build)
        eligible = tuple(values.get("CERTIFIED", list(modules)[1:]))
        assert set(modules) - set(eligible) == (
            {"base", "abl"} if g == 11 else {"base"}
        )
        fingerprints, ids = {}, {}
        for arm, filename in modules.items():
            body = git("show", f"{sha}:{filename}")
            arch = ids[arm] = ledger[job, filename]
            exact = originals[digest(body)]
            fingerprints[arm] = paths(body)
            assert not any(
                flag in body
                for flag in (b"__FILE__", b"__BASE_FILE__", b"fk-cuda-cflags")
            )
            old, prior_job, prior_node = used.get(digest(body), ("", "", ""))
            repeated = (
                ("same-name" if old == filename else "renamed") if old else "first"
            )
            builds.append(
                {
                    "g": g,
                    "job": job,
                    "arm": arm,
                    "archive": arch,
                    "source_archive": exact,
                    "file": filename,
                    "sha256": digest(body),
                    "container": node,
                    "prior_job": prior_job,
                    "prior_container": prior_node,
                    "prior": old,
                    "reuse": repeated,
                    "build_s": build[arm],
                    "mma": fingerprints[arm].get("k_mma", ""),
                    "wg": fingerprints[arm].get("k_wg", ""),
                }
            )
            used[digest(body)] = filename, job, node
        train, held, matched = {}, {}, set()
        for m, seed, arm, ratio in ratio_rows(log):
            fn = "k_mma" if m * 6 <= 2464 else "k_wg"
            fp, ref = fingerprints[arm].get(fn), fingerprints["base"].get(fn)
            same = (fp == ref) if fp and ref else None
            if seed == 1 and same:
                matched.add((arm, m))
            cases.append(
                {
                    "g": g,
                    "job": job,
                    "m": m,
                    "seed": seed,
                    "arm": arm,
                    "archive": ids[arm],
                    "ratio": ratio,
                    "role": "control"
                    if arm == "base"
                    else "candidate"
                    if arm in eligible
                    else "ablation",
                    "eligible": accepted,
                    "path": fn,
                    "matched": same,
                }
            )
            if accepted and (arm in eligible or arm == "base"):
                assert seed in [1, 3]
                (train if seed == 1 else held).setdefault(arm, {})[m] = ratio
        if accepted:
            assert set(held) == set(train) == {"base", *eligible}
            for arm, held_values in held.items():
                assert (
                    set(held_values)
                    == set(held["base"])
                    <= set(train[arm])
                    == set(train["base"])
                )
            tasks.append((g, job, eligible, train, held, build, ids, matched))
    assert [t[0] for t in tasks] == list(range(5, 19))
    return history, builds, cases, tasks


def evaluate(tasks, strategy, margin):
    predictions, case_values, job_values, skipped, total_s = [], [], [], [], 0
    for g, job, arms, train, held, builds, ids, matched in tasks:

        def read(arm, train=train, matched=matched):
            return {
                m: (1.0 if strategy.startswith("path_") and (arm, m) in matched else r)
                for m, r in train[arm].items()
            }

        picks, observed = choose(arms, read, strategy.removeprefix("path_"), margin)
        for arm in arms:
            if arm not in observed:
                skipped.append(ids[arm])
                total_s += builds[arm]
        test = {m: held[picks[m]][m] for m in held["base"]}
        predictions.append(
            dict(
                g=g,
                job=job,
                strategy=strategy,
                margin=margin,
                observed=" ".join(observed),
                deferred=" ".join(a for a in arms if a not in observed),
                selected=" ".join(f"{m}={a}" for m, a in picks.items()),
                fit=gm([read(a)[m] for m, a in picks.items()]),
                **{f"m{m}": test.get(m, "") for m in (8, 128, 1024)},
                score=gm(test.values()),
            )
        )
        case_values.extend(test.values())
        job_values.append(gm(test.values()))
    summary = dict(
        strategy=strategy,
        margin=margin,
        probed=sum(len(t[2]) for t in tasks) - len(skipped),
        deferred=len(skipped),
        deferred_build_s=round(total_s, 1),
        cases=len(case_values),
        wins=sum(r > 1 for r in case_values),
        losses=sum(r < 1 for r in case_values),
        by_cell=gm(case_values),
        by_job=gm(job_values),
        **{
            f"m{m}": gm([p[f"m{m}"] for p in predictions if p[f"m{m}"]])
            for m in (8, 128, 1024)
        },
    )
    summary["balanced"] = gm([summary["m8"], summary["m128"], summary["m1024"]])
    return predictions, summary


def order_test(tasks, margin=0.015):
    # Independent permutation within each submitted batch. Keep the base first.
    order_rows = []
    for g, _, arms, train, held, _, _, _ in tasks:
        for strategy in ("first", "stop", "all"):
            scores = []
            count = []
            for order in permutations(arms):
                selected, taken = choose(order, train.__getitem__, strategy, margin)
                scores.append(gm([held[selected[m]][m] for m in held["base"]]))
                count.append(len(taken))
            order_rows.append(
                {
                    "g": g,
                    "strategy": strategy,
                    "orderings": len(scores),
                    "min_score": min(scores),
                    "max_score": max(scores),
                    "mean_log_score": math.log(gm(scores)),
                    "expected_arms": sum(count) / len(count),
                }
            )
    return order_rows


def official_transfer(tasks, history):
    """Evaluation-only joined native readings. Never feed these to choose()."""
    jobs = {r["job"]: r for r in history}
    native = {}
    for r in read_csv(P / "results/candidate_shapes.csv"):
        if r["status"] == "PASSED" and r["us"]:
            native[int(r["archive_round"]), int(r["m"])] = r
    archive_by_sha = {
        digest(f.read_bytes()): int(f.parent.name)
        for f in P.glob("forge_archive/candidates/*/kernel.cu")
    }
    student = {x["decision_id"]: x for x in jsonl(OP / "student/status.jsonl")}
    pairs = []
    for g, job, arms, train, held, _, ids, matched in tasks:
        # G12 was interrupted before the fixed evaluation. G13's actual
        # starting source has no fixed old reading. G16/G18 left base in place.
        if g in (12, 13, 16, 18):
            continue
        s = student[f"G{g}"]
        exact = archive_by_sha[digest(git("show", s["sha"] + ":kernel.cu"))]
        candidate = native[
            next(
                n
                for n in ids.values()
                if native.get((n, 8), {}).get("commit") == s["sha"]
            ),
            8,
        ]
        assert int(candidate["evaluation_archive_round"]) == exact
        (a,) = [k for k, n in ids.items() if n == int(candidate["archive_round"])]
        assert a in arms and job in jobs
        for m, r in train[a].items():
            ref, arm = native[(ids["base"], m)], native[(ids[a], m)]
            assert int(ref["job"]) < int(job) < int(arm["job"])
            pairs.append(
                {
                    "g": g,
                    "job": job,
                    "arm": a,
                    "m": m,
                    "base_job": ref["job"],
                    "delivery_job": arm["job"],
                    "base_archive": ids["base"],
                    "candidate_archive": ids[a],
                    "delivery_archive": exact,
                    "ratio_probe": r,
                    "ratio_native": float(ref["us"]) / float(arm["us"]),
                    "matched": (a, m) in matched,
                }
            )
    return pairs


def main():
    history, builds, cases, tasks = collect()
    pairs = official_transfer(tasks, history)
    write_csv(HERE / "transfer.csv", pairs)
    print("official pairs", len(pairs))
    for masked in (False, True):
        errors = [
            abs(
                math.log(
                    (1 if masked and r["matched"] else r["ratio_probe"])
                    / r["ratio_native"]
                )
            )
            for r in pairs
        ]
        print("masked", masked, "mean absolute log error", sum(errors) / len(errors))
    write_csv(HERE / "jobs.csv", history)
    write_csv(HERE / "builds.csv", builds)
    write_csv(
        HERE / "repeat_builds.csv",
        [
            {k: v for k, v in r.items() if k not in ("mma", "wg")}
            for r in builds
            if r["prior"]
        ],
    )
    print(
        "renamed in same container",
        sum(
            r["build_s"]
            for r in builds
            if r["reuse"] == "renamed" and r["container"] == r["prior_container"]
        ),
    )
    write_csv(HERE / "ratios.csv", cases)
    preds, summaries = [], []
    orders = order_test(tasks)
    write_csv(HERE / "order.csv", orders)
    for strat in ("first", "stop", "all"):
        values = [r for r in orders if r["strategy"] == strat]
        print(
            "permuted",
            strat,
            sum(r["expected_arms"] for r in values),
            math.exp(sum(r["mean_log_score"] for r in values) / len(values)),
        )
    for strategy in (
        "base",
        "first",
        "all",
        "stop",
        "shape",
        "stop_shape",
        "threshold",
        "path_all",
        "path_shape",
        "path_threshold",
    ):
        for margin in (
            [0.015, 0.005, 0.03, 0.05] if strategy.startswith("stop") else [0.015]
        ):
            rows, summary = evaluate(tasks, strategy, margin)
            preds.extend(rows)
            summaries.append(summary)
    # Leave out influential probes and replay-only successes as sensitivity checks.
    robustness = []
    for excluded in ((8,), (16,), (8, 16), (9, 10, 16), (8, 9, 10, 16)):
        for strategy in ("first", "all", "stop", "path_all"):
            _, report = evaluate(
                [t for t in tasks if t[0] not in excluded], strategy, 0.015
            )
            robustness.append({"exclude": " ".join(map(str, excluded)), **report})
    write_csv(HERE / "sensitivity.csv", robustness)
    write_csv(HERE / "decisions.csv", preds)
    write_csv(HERE / "summary.csv", summaries)
    print("Probe wall", sum(float(r["probe_wall_s"] or 0) for r in history))
    for typ in ("first", "renamed", "same-name"):
        seconds = [r["build_s"] for r in builds if r["reuse"] == typ]
        print(typ, len(seconds), sum(seconds), median(seconds))
    valid = [r for r in cases if r["eligible"] and r["role"] == "candidate"]
    print("Matched paths", Counter(r["matched"] for r in valid))
    print(
        "Matched, beyond 1.5%",
        [
            (r["g"], r["m"], r["seed"], r["arm"], r["ratio"])
            for r in valid
            if r["matched"] and abs(r["ratio"] - 1) > 0.015
        ],
    )


if __name__ == "__main__":
    main()
