"""One role, multiple decision budgets. Individual turns stored before interpretation."""

import concurrent.futures as cf
import json
import random
import re
import time

from live import MODEL, generate
from panel import MS, SEEDS, R, features, keymap, times

MODES = ["blind", "compiler", "batch", "high"]


def public(rep, mode, acquired):
    table = times(SEEDS[:1])
    mapping = keymap(rep)
    meta = features()
    boosts = mode not in ("blind", "menu", "paired")
    lines = []
    for k, n in mapping.items():
        known = k.endswith("B") or k in acquired
        if not known and not boosts:
            continue
        entry = meta[n]["info"]
        if mode.startswith("delta") and k[1] != "B":
            base = meta[mapping[k[0] + "B"]]["info"]
            entry = [[v - w for v, w in zip(x, y)] for x, y in zip(entry, base)]
        line = k + " " + str(entry)
        if known:
            line += " measured(us) " + str(
                [round(table[n, SEEDS[0], m], 3) for m in MS]
            )
        lines.append(line)
    return "\n".join(lines)


def prompt(rep, mode, acquired):
    quota = 4 - len(acquired)
    schedule = (
        "One batch only. Order by priority."
        if mode == "batch"
        else "You may order a batch of any size or request just one, observe its timings then decide again."
    )
    if mode.startswith(("abs", "delta")):
        schedule = "One batch only. Order by priority."
        schedule += (
            " Legal IDs " + ", ".join(k for k in keymap(rep) if k[1] != "B") + "."
        )
        if mode.endswith("_adv"):
            schedule += " Estimate attainable performance separately for each parent. Compare the opportunity cost of profiling a single change versus testing a combination directly. A parent can change rank after tuning."
    if mode == "menu":
        schedule += (
            " Legal remaining IDs are "
            + ", ".join(k for k in keymap(rep) if k not in acquired and k[1] != "B")
            + "."
        )
    if mode == "paired":
        valid = [k for k in keymap(rep) if k[1] in "US" and k not in acquired]
        schedule = f"Choose at most two package requests in total, one or both now. You may observe results then ask again. S automatically buys X immediately afterwards too, costing two slots. U costs one since B is known. Order by priority. Valid remaining request IDs {valid}."
    return f"""You allocate H200 experiments for a quantized MoE down kernel. Five independent anonymous implementations A-E have the same interface. Choose one final implementation to minimize the geometric mean latency across M=8,128,1024. The harness keeps the fastest measured geometric mean automatically.
Suffix B is measured baseline, a rolled 3-stage loop with parallel redundant prefix work. S replaces the prefix with a cooperative one-warp scan. U fully unrolls the stage loop. X applies both S and U directly on that parent. All use 256 threads. Codes like AS or EU cost one test each. No assumptions on the sign or transferability of a change. Resource entries are [registers/thread, spill stores+loads bytes, code bytes] for the M=8/128 path and M=1024 path, respectively.
{("For non-B rows entries are signed changes from the corresponding B entry, not absolute counts." + chr(10) if mode.startswith("delta") else "")}{public(rep, mode, acquired)}
Already bought {acquired}. Remaining quota {quota} distinct unmeasured tests. {schedule} You may stop early if gains seem unlikely. Do not buy a baseline. Respond with only JSON like {{"buy":["AS","EU"],"why":"one short sentence"}} using your own choices. Empty buy means stop."""


def parse(answer, seen):
    obj = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", answer.strip()))
    picks = obj["buy"]
    if (
        not isinstance(picks, list)
        or len(picks) > 4 - len(seen)
        or len(set(picks)) != len(picks)
    ):
        raise ValueError()
    if any(not re.fullmatch("[A-E][USX]", k) or k in seen for k in picks):
        raise ValueError()
    return picks


def session(item):
    mode, rep = item
    dest = R / "arena" / f"{mode}-{rep}.jsonl"
    if dest.exists():
        return
    bought = []
    with dest.open("x") as f:
        while len(bought) < 4:
            req = dict(
                model=MODEL,
                max_tokens=512,
                thinking={"type": "disabled"},
                messages=[{"role": "user", "content": prompt(rep, mode, bought)}],
            )
            cap = 16384 if mode == "long" else 4096
            if mode in ("high", "long"):
                req.update(
                    max_tokens=cap,
                    thinking=dict(type="enabled", budget_tokens=cap - 1),
                    output_config=dict(effort="high"),
                )
            rec = dict(
                mode=mode,
                rep=rep,
                request=req,
                start=time.time(),
                before=bought.copy(),
                buy=[],
            )
            try:
                rec.update(generate(req))
                actions = parse(rec["answer"], bought)
                if mode == "paired":
                    if (
                        any(a[1] not in "US" for a in actions)
                        or len(actions) + sum(k[1] != "X" for k in bought) > 2
                    ):
                        raise ValueError()
                    actions = [
                        k[0] + op
                        for k in actions
                        for op in ("SX" if k[1] == "S" else "U")
                    ]
                rec["buy"] = actions
            except Exception as exc:
                rec["error"] = type(exc).__name__
            rec["seconds"] = time.time() - rec["start"]
            print(
                mode,
                rep,
                rec["buy"],
                rec.get("error", ""),
                round(rec["seconds"], 2),
                flush=True,
            )
            f.write(json.dumps(rec) + "\n")
            f.flush()
            bought.extend(rec["buy"])
            if mode == "paired" and sum(k[1] != "X" for k in bought) == 2:
                break
            if not rec["buy"] or mode == "batch" or mode.startswith(("abs", "delta")):
                break


if __name__ == "__main__":
    (R / "arena").mkdir(exist_ok=True)
    jobs = [(m, i) for i in range(8) for m in MODES]
    random.Random(81624).shuffle(jobs)
    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(session, jobs))
