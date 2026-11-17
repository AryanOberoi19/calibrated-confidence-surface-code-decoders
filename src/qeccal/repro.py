"""Compare regenerated result files with the committed ones (reproducibility package).

A text result (CSV, Markdown) reproduces when, line by line, the text around the numbers is identical, every
integer (counts, flags, denominators) is identical, and every other number agrees within platform
floating-point noise (relative RTOL) or within one unit of its last printed digit (a rounding boundary).
Images are regenerated but not compared byte for byte: fonts and metadata differ between machines.
"""
import pathlib
import re

RTOL, ATOL = 1e-3, 1e-12
_NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
TEXT_SUFFIXES = {".csv", ".md", ".txt", ".json", ".tex"}


def _is_int(tok: str) -> bool:
    return "." not in tok and "e" not in tok.lower()


def _last_unit(tok: str) -> float:
    mant, _, exp = tok.lower().partition("e")
    decimals = len(mant.split(".", 1)[1]) if "." in mant else 0
    return 10.0 ** (int(exp or 0) - decimals)


def _close(a: str, b: str, rtol: float, atol: float) -> tuple[bool, float]:
    """(agree, relative difference) for two numeric tokens."""
    if _is_int(a) and _is_int(b):
        return int(a) == int(b), (0.0 if int(a) == int(b) else float("inf"))
    x, y = float(a), float(b)
    d, scale = abs(x - y), max(abs(x), abs(y))
    rel = d / scale if scale else 0.0
    ok = d <= atol + rtol * scale or d <= max(_last_unit(a), _last_unit(b)) * (1 + 1e-9)
    return ok, rel


def compare_text(a: str, b: str, rtol: float = RTOL, atol: float = ATOL) -> tuple[str, str]:
    """Compare committed text a with regenerated text b. Status: identical, tolerance or different."""
    if a == b:
        return "identical", ""
    la, lb = a.splitlines(), b.splitlines()
    if len(la) != len(lb):
        return "different", f"line count {len(la)} vs {len(lb)}"
    worst = 0.0
    for i, (x, y) in enumerate(zip(la, lb), 1):
        if x == y:
            continue
        nx, ny = _NUM.findall(x), _NUM.findall(y)
        if _NUM.split(x) != _NUM.split(y) or len(nx) != len(ny):
            return "different", f"line {i}: text differs: {x[:100]!r} vs {y[:100]!r}"
        for p, q in zip(nx, ny):
            if p == q:
                continue
            ok, rel = _close(p, q, rtol, atol)
            if not ok:
                return "different", f"line {i}: {p} vs {q}"
            worst = max(worst, rel)
    return "tolerance", f"largest relative difference {worst:.2g}"


def compare_file(name: str, committed: bytes, current: bytes | None) -> tuple[str, str]:
    """Status of one result file: identical, tolerance, different, missing or image (not compared)."""
    if current is None:
        return "missing", "not regenerated"
    if pathlib.PurePath(name).suffix.lower() not in TEXT_SUFFIXES:
        return "image", "regenerated" if current != committed else "unchanged"
    return compare_text(committed.decode("utf-8"), current.decode("utf-8"))
