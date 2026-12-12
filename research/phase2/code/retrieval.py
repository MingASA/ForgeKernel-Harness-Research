"""Match representation. All example choices have neutral language and the same schema."""

from common import WORK, digest
from effects import read_table
from hybrid import EARLY, LATE, D, R, arms, manifests, reference
from panel import MS, PARENTS, SEEDS
from strict import cf, job, json, random
from transfer2 import compact, render


def cases():
    make = render()
    refs = reference()
    db = manifests()
    table = read_table()

    def resources(p, sc):
        return [compact(refs[db[n]["hash"]]) for n in arms(p, sc)]

    def vec(p, sc):
        x, y = resources(p, sc)
        return [j[0] - i[0] for i, j in zip(x, y)]

    for sc in (0, 1):
        for p in PARENTS if sc else LATE:
            x, y = resources(p, sc)
            nearest = min(
                range(len(EARLY)),
                key=lambda i: sum(
                    (a - b) ** 2 for a, b in zip(vec(p, sc), vec(EARLY[i], 0))
                ),
            )
            q = make(p, "history").split("Answer only JSON with fields order")[0]
            lines = q.splitlines()
            examples = lines[-6:]
            assert all("speedup small" in line for line in examples)
            q = "\n".join(lines[:-7])
            a, b = arms(p, sc)
            if sc:

                def source(name):
                    f = WORK / "build" / db[name]["source"] / "kernel.cu"
                    assert digest(f.read_bytes()) == db[name]["source"]
                    return f.read_text()

                s = source(a)
                assert D.sub(lambda m: m[1] + " 3", s) == source(b)
                r = refs[db[a]["hash"]]
                entry = {
                    k: [v["reg"], v["spill"]]
                    for k, v in r["entries"].items()
                    if "down_kernel" in k
                }
                elapsed = [table["confirm", a, SEEDS[0], m] for m in MS]
                m = D.search(s)
                import re

                loop = re.sub(
                    r"//[^\n]*|/\*.*?\*/",
                    "",
                    s[m.start() : s.index("\n    }", m.end()) + 6],
                    flags=re.S,
                )
                q = q.split("Current microseconds")[0].replace(
                    "#pragma unroll.", "#pragma unroll 3."
                )
                q += f"Current microseconds {elapsed}. Registers per thread and spill bytes by entry {entry}. The following is the rolled stage body.\n{loop}\nCompiled before -> after, [[small registers, spill bytes], [large registers, spill bytes]] {x} -> {y}."
            for i in range(3):
                rng = random.Random(830501 + 7 * p + i + sc * 1000)
                for mode, indices in [
                    ("none", []),
                    ("uniform", [rng.randrange(6)]),
                    ("last", [5]),
                    ("nearest", [nearest]),
                    ("shuffle", rng.sample(range(6), 6)),
                ]:
                    prompt = q + "\n"
                    if indices:
                        prompt += (
                            "Earlier observations from different implementations. Speedup above 1 means faster.\n"
                            + "\n".join(examples[n] for n in indices)
                            + "\n"
                        )
                    prompt += """Choose whether to spend one measurement on this change. Choose true if you expect overall improvement, false otherwise. Return ONLY one JSON object matching this schema, with no prose outside the object.
{"measure": boolean, "small": "faster" | "slower", "large": "faster" | "slower", "why": string of at most 40 words}"""
                    yield (p, mode, i, prompt), sc, [EARLY[n] for n in indices]


def launch(t):
    args, sc, examples = t
    return dict(job(args), scan=sc, examples=examples)


if __name__ == "__main__":
    jobs = list(cases())
    random.Random(61611).shuffle(jobs)
    with cf.ThreadPoolExecutor(5) as pool, (R / "retrieval.jsonl").open("x") as f:
        for ft in cf.as_completed([pool.submit(launch, t) for t in jobs]):
            f.write(json.dumps(ft.result()) + "\n")
            f.flush()
