"""All reviewed replication proposals passing the original compiler filter, plus a new cross."""

from common import OUT, WORK, read_csv, write_csv
from compile import build
from short_loop import perturb


def main():
    parents = {
        r["sha256"]: int(r["archive"])
        for f in ["cubin", "extra"]
        for r in read_csv(OUT / (f + ".csv"))
    }
    rows = []
    for r in read_csv(OUT / "scores.csv"):
        if r["mode"] != "repeat" or r["result"] != "novel" or r["resource_ok"] != "True":
            continue
        rows.append(
            dict(
                task=r["task"],
                parent_archive=parents[r["parent"]],
                name=r["mode"] + "_" + r["case"],
                sha256=r["sha"],
            )
        )
    assert len(rows) == 17
    path = WORK / "variants/d43_u3_rep.cu"
    path.write_text(perturb((WORK / "edits/repeat/down-21-retire-0.cu").read_text()))
    info = build(path)
    assert info["rc"] == 0
    rows.append(dict(task="down", parent_archive=43, name=path.stem, sha256=info["sha256"]))
    for f in ("variants", "reviewed"):
        for r in read_csv(OUT / (f + ".csv")):
            if r["name"] in ("d43_u3", "d43_u3_scan", "long_down-21-retire-0"):
                rows.append(
                    dict(task="down", parent_archive=43, name=r["name"], sha256=r["sha256"])
                )
    for r in read_csv(OUT / "cubin.csv"):
        if r["task"] == "down" and r["archive"] in ["40", "44", "45", "58"]:
            rows.append(
                dict(
                    task="down",
                    parent_archive=43 if r["archive"] in ["40", "44"] else 56,
                    name="d" + r["archive"],
                    sha256=r["sha256"],
                )
            )
    write_csv(OUT / "rep_checked.csv", rows)


if __name__ == "__main__":
    main()
