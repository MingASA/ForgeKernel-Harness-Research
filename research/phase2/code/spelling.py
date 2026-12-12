"""Separate bare versus explicit trip-count unrolling, including U2."""

import concurrent.futures as cf
import json

from atlas import D, R, snapshot
from common import WORK, digest, jsonl, read_csv


def run():
    records = {
        z["sha"]: z
        for f in ["builds", "path_refs", "hybrid"]
        for z in jsonl(R / (f + ".jsonl"))
    }
    records.update(
        {r["sha"]: r for r in json.loads((R / "features.json").read_text()).values()}
    )
    files = {}
    refs = {}
    for z in read_csv(R / "points.csv"):
        if z["axis"] != "stageU" or z["base"] != "1":
            continue
        text = (WORK / "build" / z["sha"] / "kernel.cu").read_text()

        def repl(m):
            return m[1] + " " + m[3]

        exp = D.sub(repl, text)
        sh = digest(exp.encode())
        refs[z["archive"]] = [
            D.search(text)[3],
            digest(D.sub(lambda m: m[1], text).encode()),
            sh,
        ]
        if sh not in records:
            files[sh] = exp
    (R / "spell_map.json").write_text(json.dumps(refs, indent=1) + "\n")
    with cf.ThreadPoolExecutor(4) as pool, (R / "spell_builds.jsonl").open("x") as f:
        for z in pool.map(lambda k: snapshot(k, files[k]), files):
            f.write(json.dumps(z) + "\n")
            f.flush()


if __name__ == "__main__":
    run()
