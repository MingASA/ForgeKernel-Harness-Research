"""Evaluate sealed output blocks separately from generation."""

import concurrent.futures
import json
import re
import sys

from common import OUT, TASKS, WORK, digest, read_csv, source, write_csv
from compile import CACHE, build
from edits import apply
from elftools.elf.elffile import ELFFile

# Parent of first trial, then accepted images in order (score-side only).
PARENTS = {
    "down": {19: [40, 42, 43], 37: [45, 56, 57, 56]},
    "gate16": {16: [28, 29, 30, 31, 35, 37, 41]},
}
BIN = {(r["task"], int(r["archive"])): r for r in read_csv(OUT / "cubin.csv")}


def prepare():
    # Some final KEEP sources are materialised separately from the initial smoke alias.
    extra = []
    for task, groups in PARENTS.items():
        for n in sorted(set(sum(groups.values(), []))):
            if (task, n) not in BIN:
                r = build(source(TASKS[task], n))
                BIN[task, n] = r
                extra.append(dict(task=task, archive=n, **r))
    if extra:
        write_csv(OUT / "extra.csv", extra)


def functions(sha):
    with (CACHE / sha / "device.cubin").open("rb") as f:
        elf = ELFFile(f)
        return {
            s.name: digest(s.data()) for s in elf.iter_sections() if s.name.startswith(".text.")
        }


def score(f):
    r = json.loads(f.read_text())
    k, i = r["task"], r["iteration"]
    start = max(x for x in PARENTS[k] if x < i)
    past = [BIN[k, n] for n in PARENTS[k][start][: i - start + 1]]
    assert past[-1]["sha256"] == r["source"]
    src = (CACHE / r["source"] / "kernel.cu").read_text()
    usage = r.get("usage", {})
    row = dict(
        mode=f.parent.name,
        case=f.stem,
        task=k,
        i=i,
        arm=r["case"].split("-")[-1],
        rep=r["rep"],
        parent=r["source"],
        tokens=usage.get("output_tokens", 0),
        uncached=usage.get("input_tokens", 0),
        cached=usage.get("cache_read_input_tokens", 0),
        thinking=usage.get("output_tokens_details", {}).get("thinking_tokens", 0),
        seconds=r["seconds"],
        result=r.get("stop", "error"),
        sha="",
        cubin="",
        regs="",
        spills="",
        changed="",
        resource_ok=False,
        compile_sec="",
        diagnostic="",
    )
    if r.get("stop") != "end_turn":
        return row
    try:
        changed = apply(src, r["answer"])
    except ValueError as e:
        row["result"] = str(e)
        return row
    dst = WORK / "edits" / f.parent.name / (f.stem + ".cu")
    dst.parent.mkdir(exist_ok=True, parents=True)
    dst.write_text(changed)
    info = build(dst)
    sha = info["sha256"]
    log = (CACHE / sha / "build.log").read_text()
    row.update(sha=sha, cubin=info["cubin"], regs=info["regs"], compile_sec=info["seconds"])
    if info["rc"]:
        row.update(
            result="build",
            diagnostic=next((x for x in log.splitlines() if "error" in x), log[:120])[:180],
        )
        return row
    row["result"] = "repeat" if info["cubin"] in [x["cubin"] for x in past] else "novel"
    before = functions(r["source"])
    after = functions(sha)
    row["changed"] = " ".join(
        sorted(x[6:] for x in before.keys() | after.keys() if before.get(x) != after.get(x))
    )
    row["spills"] = sum(int(x) for x in re.findall(r"(\d+) bytes spill", log))
    row["resource_ok"] = row["spills"] == 0 and all(int(x) <= 128 for x in row["regs"].split())
    return row


def main():
    prepare()
    selected = sys.argv[1:]
    files = [
        p
        for mode in (selected or ["live", "long", "off", "repeat", "scope"])
        for p in sorted((OUT / mode).glob("*.json"))
    ]
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(score, files))
    if selected and (OUT / "scores.csv").exists():
        rows = [r for r in read_csv(OUT / "scores.csv") if r["mode"] not in selected] + rows
    write_csv(OUT / "scores.csv", rows)
    import collections

    for mode in sorted({r["mode"] for r in rows}):
        for arm in sorted({r["arm"] for r in rows if r["mode"] == mode}):
            block = [r for r in rows if r["arm"] == arm and r["mode"] == mode]
            print(
                mode,
                arm,
                len(block),
                collections.Counter(r["result"] for r in block),
                sum(int(x["tokens"]) for x in block),
            )
            for r in block:
                if r["result"] == "novel":
                    print(r["case"], r["regs"], r["spills"], r["changed"][:72])


if __name__ == "__main__":
    main()
