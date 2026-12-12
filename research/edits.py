"""Strict patch decoding, independent of archives and scores."""

import re


def apply(src, answer):
    text = answer.strip()
    if re.search(r"^EXHAUSTED\b", text, re.M):
        raise ValueError("exhausted")
    edits = []
    for m in re.finditer(r"^REPLACE (\d+) (\d+)[ \t]*\n(.*?)^END[ \t]*$", text, re.M | re.S):
        a, b, chunk = m.groups()
        edits.append((int(a), int(b), chunk))
    if not edits or len(edits) != len(re.findall(r"^REPLACE\b", text, re.M)):
        raise ValueError("format")
    lines = src.splitlines(keepends=True)
    prev = len(lines) + 1
    for lo, hi, chunk in sorted(edits, reverse=True):
        if not 1 <= lo <= hi < prev:
            raise ValueError("range")
        if re.search(r"#(?![ \t]*pragma\s+unroll\b)|\\\n|\?\?=|%:|\x00", chunk):
            raise ValueError("preprocessor")
        lines[lo - 1 : hi] = [chunk]
        prev = lo
    return "".join(lines)
