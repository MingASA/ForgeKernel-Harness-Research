"""Independent re-sample, plus retention of the original G5 scope."""

import json

from common import OUT, WORK, digest
from live import run


def seal_again(folder):
    folder.mkdir(exist_ok=False)
    for f in sorted((WORK / "packets").glob("*.json")):
        rec = json.loads(f.read_text())
        assert rec["sha256"] == digest(rec["prompt"].encode())
        (folder / f.name).write_bytes(f.read_bytes())
        if "retire" not in f.stem:
            continue
        # Scope copied from the pre-edit teacher direction, no named solution or metric.
        target = (
            "k_mma K-block consume body only. k_wg is out of scope"
            if rec["task"] == "gate16"
            else "D0.9 stage body only. CTA indexing, tile mapping and epilogue are out of scope"
        )
        insert = f"\n- Binding scope from the original diagnosis: {target}. Keep all other paths unchanged.\n"
        rec["case"] = rec["case"].replace("retire", "scope")
        rec["prompt"] = rec["prompt"].replace("\nPropose ONE", insert + "\nPropose ONE")
        rec["sha256"] = digest(rec["prompt"].encode())
        (folder / (rec["case"] + ".json")).write_text(json.dumps(rec, ensure_ascii=False))


if __name__ == "__main__":
    folder = WORK / "replicate_packets"
    if not folder.exists():
        seal_again(folder)
    run(folder, OUT / "repeat", 1, 24576, 9)
