import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from challenge import options
from common import digest
from edits import apply
from short_loop import perturb

SRC = "int x=0;\n#pragma unroll 1\nfor (int i = 0; i < 3; ++i) x += i;\n"


def test_independent_edits_commute():
    record = dict(source=digest(SRC.encode()), stop="end_turn", answer="REPLACE 1 1\nint x=1;\nEND")
    proposals = options(SRC, record)
    assert proposals["model"].startswith("int x=1;")
    assert proposals["both"] == proposals["loop"].replace("x=0", "x=1")
    assert "unroll 3" in proposals["both"]
    with pytest.raises(ValueError, match="wrong parent"):
        options(SRC + " ", record)
    with pytest.raises(ValueError, match="incomplete"):
        options(SRC, dict(record, stop="max_tokens"))


def test_ambiguous_loop_or_overlapping_model_patch_never_crosses():
    assert perturb(SRC * 2) is None
    assert perturb(SRC.replace("i < 3", "i < N")) is None
    variants = options(
        SRC,
        dict(
            source=digest(SRC.encode()),
            stop="end_turn",
            answer="REPLACE 2 2\n#pragma unroll 2\nEND",
        ),
    )
    assert set(variants) == {"loop", "model"}


@pytest.mark.parametrize(
    "bad",
    [
        "REPLACE 2 4\ninvalid\nEND",
        'REPLACE 1 1\n#include "x"\nEND',
        "REPLACE 1 2\na\nEND\nREPLACE 2 3\nb\nEND",
        "EXHAUSTED",
        "",
    ],
)
def test_refuse_non_patch_or_invalid_edits(bad):
    with pytest.raises(ValueError):
        apply(SRC, bad)
