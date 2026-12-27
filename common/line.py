"""The lines of a process's output that programs read, in Python: the one reader of them, and the writer for a program
that is not C++ (experiments.run, of what it does to a run). common/line.h says the form, and writes it in C++:

    <seconds> <who>: <kind> <name>=<value> <name>=<value> ...

An event's kind is one word; a counts line's is "counts" and one word more. A value is a number, a list of numbers
([3,7]) or a text between double quotes. Any other line is a sentence for a person: read() gives None for it.

  uv run -m common.line KIND [NAME=VALUE ...] FILE ...     exit 0 if a file has a line of that kind with those
                                                           values (a text's without its quotes), else 1
"""
import re
import sys
from typing import NamedTuple

VERSION = 2     # common/line.h's events_version: what the events' kinds and names mean

VALUE = r'-?\d+(?:\.\d+)?|\[[-\d,]*\]|"(?:[^"\\]|\\.)*"'
FORM = re.compile(rf"^\s*(-?\d+\.\d{{3}}) ([a-z]+(?: \d+)?): ([a-z_]+(?: [a-z_]+)?)((?: \w+=(?:{VALUE}))+)\s*$")
PAIR = re.compile(rf" (\w+)=({VALUE})")


class Line(NamedTuple):
    time: float     # s since the run's origin
    speaker: str    # whose line it is: "node 3", "requester 20", "run"
    kind: str       # an event's ("ready"), or a counts line's ("counts steps")
    values: dict    # by name, in the order written: a number, a list of numbers or a text

    @property
    def is_counts(self):
        """it is a counts line (else an event)"""
        return self.kind.startswith("counts ")

    @property
    def number(self):
        """the speaker's number: the node's, the requester's (None: the run's)"""
        _, _, number = self.speaker.partition(" ")
        return int(number) if number else None


def value_of(text):
    if text.startswith('"'):
        return re.sub(r"\\(.)", lambda m: "\n" if m[1] == "n" else m[1], text[1:-1])
    if text.startswith("["):
        return [int(x) for x in text[1:-1].split(",") if x]
    return float(text) if "." in text else int(text)


def read(line):
    """a line of a process's output: its Line, or None when it is a sentence"""
    m = FORM.match(line)
    return Line(float(m[1]), m[2], m[3], {k: value_of(v) for k, v in PAIR.findall(m[4])}) if m else None


def read_all(text):
    """the Lines of a process's output, in its order"""
    return [x for x in map(read, text.splitlines()) if x]


def event(x):
    """an event's Line as an object: {"t", "e": its kind, what it carries}; a node's with its `node`"""
    return {"t": x.time, "e": x.kind} | ({"node": x.number} if x.speaker.startswith("node ") else {}) | x.values


def text_of(value):
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'
    return "[" + ",".join(str(int(x)) for x in value) + "]"


def write(time, speaker, kind, /, **values):
    """the line: at that time, of that speaker and kind, with those values (at least one, of any name)"""
    return f"{time:10.3f} {speaker}: {kind}" + "".join(f" {name}={text_of(v)}" for name, v in values.items())


def main(argv):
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
