"""The lines of a process's output that programs read, read and written in Python. common/line.h says their form.

uv run -m common.line KIND [NAME=VALUE ...] FILE ...     exit 0 if a file has a line of that kind with those
                                                         values (a text's without its quotes), else 1
"""

import re
import sys
from collections.abc import Iterable
from typing import Any, NamedTuple

VERSION = 2  # events_version of common/line.h

VALUE = r'-?\d+(?:\.\d+)?|\[[-\d,]*\]|"(?:[^"\\]|\\.)*"'
FORM = re.compile(rf"^\s*(-?\d+\.\d{{3}}) ([a-z]+(?: \d+)?): ([a-z_]+(?: [a-z_]+)?)((?: \w+=(?:{VALUE}))+)\s*$")
PAIR = re.compile(rf" (\w+)=({VALUE})")


type Value = float | str | list[int]


class Line(NamedTuple):
    time: float  # s since the run's origin
    speaker: str  # whose line it is: "node 3", "requester 20", "run"
    kind: str  # an event's ("ready"), or a counts line's ("counts steps")
    values: dict[str, Any]  # by name, in the order written: a number, a list of numbers or a text

    @property
    def is_counts(self) -> bool:
        """False: it is an event."""
        return self.kind.startswith("counts ")

    @property
    def number(self) -> int:
        """The node's or the requester's (-1: the speaker is the run)."""
        _, _, number = self.speaker.partition(" ")
        return int(number) if number else -1


def value_of(text: str) -> Value:
    if text.startswith('"'):
        return re.sub(r"\\(.)", lambda m: "\n" if m[1] == "n" else m[1], text[1:-1])
    if text.startswith("["):
        return [int(x) for x in text[1:-1].split(",") if x]
    return float(text) if "." in text else int(text)


def read(line: str) -> Line | None:
    """The Line that a line of a process's output is, or None if it is a sentence for a person."""
    m = FORM.match(line)
    return Line(float(m[1]), m[2], m[3], {k: value_of(v) for k, v in PAIR.findall(m[4])}) if m else None


def read_all(text: str) -> list[Line]:
    """The Lines of a process's output, in its order."""
    return [x for x in map(read, text.splitlines()) if x]


def event(x: Line) -> dict[str, Any]:
    """An event as a dict: its time "t", its kind "e", its "node" if a node wrote it, and what it carries."""
    return {"t": x.time, "e": x.kind} | ({"node": x.number} if x.speaker.startswith("node ") else {}) | x.values


def text_of(value: Value | Iterable[int]) -> str:
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    return "[" + ",".join(str(int(x)) for x in value) + "]"


def write(time: float, speaker: str, kind: str, /, **values: Value | Iterable[int]) -> str:
    """A line of this form. It needs at least one value."""
    return f"{time:10.3f} {speaker}: {kind}" + "".join(f" {name}={text_of(v)}" for name, v in values.items())


def main(argv: list[str]) -> int:
    kind, rest = argv[0], argv[1:]
    want = dict(a.split("=", 1) for a in rest if "=" in a)
    for path in (a for a in rest if "=" not in a):
        with open(path, errors="replace") as f:
            for x in map(read, f):
                if x and x.kind == kind and all(str(x.values.get(k)) == v for k, v in want.items()):
                    return 0
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
