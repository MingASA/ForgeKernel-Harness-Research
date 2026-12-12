"""Real concurrent compilation plus advisory scheduling from the unchanged model."""

import concurrent.futures as cf
import json
import random
import re
import time

import compile as compiler
from common import WORK, digest, jsonl
from effects import read_table
from hybrid import EARLY, LATE, D, R, arms, manifests
from live import MODEL, generate
from panel import MS, SEEDS


def decide(prompt):
    req = dict(
        model=MODEL,
        max_tokens=768,
        thinking={"type": "disabled"},
        messages=[dict(role="user", content=prompt)],
    )
    rec = dict(request=req, start=time.time())
    try:
        rec.update(generate(req))
        j = json.loads(re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", rec["answer"]))
        assert j["order"] in ["bare", "three", "skip"]
        assert j["small"] in ["faster", "slower"] and j["large"] in ["faster", "slower"]
        rec["decision"] = j
    except Exception as exc:
        rec["error"] = type(exc).__name__
    rec["end"] = time.time()
    return rec


def build(src):
    path = compiler.CACHE / (digest(src.encode()) + ".cu")
    path.write_text(src)
    start = time.time()
    r = compiler.build(path)
    r.update(start=start, end=time.time())
    return r


def experiment():
    compiler.CACHE = WORK / "overlap"
    compiler.CACHE.mkdir(exist_ok=True)
    db = manifests()
    cohort = EARLY + LATE
    random.Random(21927).shuffle(cohort)
    from hybrid import reference

    refs = reference()
    series = read_table()
    dest = R / "overlap.jsonl"
    done = {x["parent"] for x in jsonl(dest)} if dest.exists() else set()
    with cf.ThreadPoolExecutor(3) as pool, dest.open("a") as f:
        for p in cohort:
            if p in done:
                continue
            b = arms(p, 0)[0]
            src = (WORK / "build" / db[b]["source"] / "kernel.cu").read_text()
            m = D.search(src)
            assert m[2] == "1" and m[3] == "3"
            start = m.start()
            stop = src.index("\n    }", m.end()) + 6
            snippet = re.sub(r"//[^\n]*|/\*.*?\*/", "", src[start:stop], flags=re.S)
            assert len(snippet) < 11000
            label, seed = ("transfer", 160001) if p in EARLY else ("confirm", SEEDS[0])
            elapsed = [series[label, b, seed, m] for m in MS]
            state = {
                k: [v["reg"], v["spill"]]
                for k, v in refs[db[b]["hash"]]["entries"].items()
                if "down_kernel" in k
            }
            prompt = f"""You tune an H200 W4A8 MoE down CUDA kernel with 256-thread CTAs. One more candidate can be measured if worth testing. Predict whether full unrolling this loop helps each path (small BM8 for M8/128, large BM24 for M1024). Decide to order bare #pragma unroll, explicit #pragma unroll 3, or skip. Minimize geometric mean latency across these three shapes. Current microseconds {elapsed}. Registers per thread and spill bytes by entry {state}. The following is the rolled stage body.
{snippet}
Answer only JSON with fields order (bare/three/skip), small (faster/slower), large (faster/slower), and why (at most 60 words)."""
            t = time.time()
            fut = pool.submit(decide, prompt)
            jobs = {
                k: pool.submit(build, D.sub(lambda x: x[1] + u, src))
                for k, u in [("bare", ""), ("three", " 3")]
            }
            # Materialize before launching the next parent
            c = {k: v.result() for k, v in jobs.items()}
            r = fut.result()
            end = time.time()
            row = dict(parent=p, begin=t, end=end, model=r, builds=c)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(p, r.get("decision", {}).get("order"), end - t, flush=True)


if __name__ == "__main__":
    experiment()
