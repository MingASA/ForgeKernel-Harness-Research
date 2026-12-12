"""Offline invariants. No generated candidate or live API is executed by tests."""

import json
from collections import Counter
from html.parser import HTMLParser

import pytest
from arena import parse, prompt
from atlas import ROOT, R, options
from common import jsonl, read_csv
from controller import Observation, acquire
from panel import MS, SEEDS, keymap, times


def test_acquisition_can_escape_and_abstain():
    history = [Observation((26, 0), (0.82, 0.86, 1.07))]
    assert not acquire((8, -14), history)[0]
    assert acquire((8, -14), history, cover=True) == (True, "outside")
    assert not acquire((26, 0), history, cover=True)[0]
    assert acquire((26, 0), history, per_entry=True)[0]
    assert acquire((0, 0), [])[0]


def test_domain_preserves_origin():
    src = "constexpr int kLargeStages = 5;\n"
    result = list(options("gate8", src))
    assert [x[1] for x in result] == [2, 4, 5]
    assert result[-1][2] == src
    assert not list(options("down", "// #pragma unroll 1\nfor (int s = 0; s < 3; ++s)"))


def test_cache_and_launch_scope():
    sources = read_csv(R / "points.csv")
    raw = jsonl(R / "builds.jsonl")
    assert len({p["parent"] for p in sources}) == 389
    assert {r["sha"] for r in raw} == {p["sha"] for p in sources}
    fail = {r["sha"] for r in raw if r["rc"]}
    assert len(fail) == 19
    assert {(p["axis"], p["value"]) for p in sources if p["sha"] in fail} == {
        ("smallPair", "128")
    }
    for fname, counts in [("focus", [26]), ("planned", [96, 15])]:
        meta = json.loads((R / (fname + ".json")).read_text())
        assert sorted(map(len, meta["groups"].values()), reverse=True) == counts
        assert not set(meta["seeds"]).intersection(SEEDS)
        for group in meta["groups"].values():
            assert len({r["name"] for r in group}) == len(group)
            assert all(r["source"] not in fail for r in group)


def test_model_never_sees_unbought_timings():
    table = times(SEEDS[:1])
    responses = 0
    for f in (R / "arena").glob("*.jsonl"):
        seen = []
        for r in jsonl(f):
            assert seen == r["before"]
            mapping = keymap(r["rep"])
            text = r["request"]["messages"][0]["content"]
            assert text == prompt(r["rep"], r["mode"], seen)
            evidence = {
                line[:2]: line.split("measured(us) ")[1]
                for line in text.splitlines()
                if "measured(us)" in line
            }
            assert set(evidence) == set(seen) | {k for k in mapping if k.endswith("B")}
            for code, values in evidence.items():
                assert json.loads(values) == [
                    round(table[mapping[code], SEEDS[0], m], 3) for m in MS
                ]
            assert all(
                s not in text
                for s in ("d40", "d42", "d56", "100019", "113117", "_scan", "retire-0")
            )
            seen.extend(r["buy"])
            responses += 1
    assert responses == 127


def test_retrieval_is_prefix_only():
    trial = jsonl(R / "retrieval.jsonl")
    assert len(trial) == 165
    for r in trial:
        assert set(r["examples"]) <= {29, 30, 32, 33, 37, 39}
        assert r["parent"] >= 40
        assert r["request"]["messages"][0]["content"].count("speedup small") == len(
            r["examples"]
        )
        assert r["model"] == "deepseek-flash"
        assert r["stop"] == "end_turn"


def test_invalid_decisions():
    for action in [
        ["AS", "AS"],
        ["AB"],
        ["FS"],
        ["EX", "DX", "CX", "BX", "AX"],
        ["CS"],
    ]:
        with pytest.raises(ValueError):
            parse(json.dumps(dict(buy=action)), ["CS"])


def test_path_audit():
    raw = read_csv(R / "certificates.csv")
    audited = read_csv(R / "section_audit.csv")
    assert len(raw) == len(audited) == 34
    assert sum(int(r["matched"]) for r in raw) == 28
    for a, b in zip(raw, audited):
        assert (a["small"], a["large"]) == (b["small"], b["large"])
        assert (a["matched"] == "1") == (int(b["mismatch"]) == 0)
    assert all(r["matched"] == "1" for r in read_csv(R / "effects.csv"))
    assert sum(r["flip"] == "1" for r in read_csv(R / "pairs.csv")) == 20


def test_budgets():
    ledger = read_csv(R / "accounting.csv")
    assert sum(int(r["requests"]) for r in ledger) == 502
    assert (
        sum(sum(int(r[k]) for k in ["uncached", "cached", "output"]) for r in ledger)
        == 722120
    )
    counts = Counter()
    for r in read_csv(R / "permutations.csv"):
        counts[r["policy"]] += int(r["orders"])
        if r["policy"] == "cover":
            assert int(r["misses"]) == 0
    assert set(counts.values()) == {518400}
    for r in read_csv(R / "games.csv"):
        assert 0 <= int(r["replay_n"]) <= 4


def test_plot():
    class Parser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.labels = set()
            self.selectors = set()
            self.plots = set()

        def handle_starttag(self, t, attrs):
            d = dict(attrs)
            if t == "label":
                self.labels.add(d["for"])
            if t == "input":
                self.selectors.add(d["id"])
            if d.get("class", "").startswith("plot "):
                self.plots.add(d["class"][5:])

    p = Parser()
    p.feed((ROOT / "explore.html").read_text())
    assert p.labels == p.selectors == p.plots
    assert len(p.plots) == 12
