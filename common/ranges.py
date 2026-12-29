"""Lists of CPUs or nodes written as ranges (0-3,7)."""

from collections.abc import Iterable


def parse_list(text: str) -> list[int]:
    """'0-3,7' -> [0, 1, 2, 3, 7]: CPUs or nodes; empty parts are skipped (ValueError if a part is not a number
    or a range of them)"""
    out: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        lo, dash, hi = part.partition("-")
        out += range(int(lo), int(hi) + 1) if dash else [int(lo)]
    return out


def fmt_list(items: Iterable[int]) -> str:
    """[0, 1, 2, 3, 7] -> '0-3,7'"""
    items = sorted(items)
    out, i = [], 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and items[j + 1] == items[j] + 1:
            j += 1
        out.append(str(items[i]) if i == j else f"{items[i]}-{items[j]}")
        i = j + 1
    return ",".join(out)
