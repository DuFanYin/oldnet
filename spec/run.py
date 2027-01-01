#!/usr/bin/env python3
"""Run TLC, and hold what comes of it against expected.tsv. With Java and TLC at hand (the oldnet container has both):

  run.py <layer>/<model>/<kind>/<name> [TLC options]    one configuration, with TLC's output
  run.py --fast                                         every configuration that takes a few seconds, several at once:
                                                        a minute or two in all
  run.py --all                                          every configuration there is: hours
  run.py --within <seconds>                             those that take no longer by expected.tsv
  run.py --changed                                      runs nothing: tells which lines of expected.tsv were checked on
                                                        another text of their model or configuration than today's

A path after any of the four keeps it to what is under it. The first three take, before the path, --changed: only what
--changed tells; and --write: what came out goes into the table.

A configuration is of one of four kinds. In worlds/ the model holds. In broken/ a rule is another, and in premises/ a
premise does not hold: a property must fail. In apart/ is what is said of a model beside its worlds and broken
variants: that a state comes about, or that a change of a rule holds. A world is checked on the model
(<model>/<Model>.tla), the others on the module that extends it with what they swap in
(<model>/broken/<Model>Broken.tla). The model's directory,
observed/ideal/ (for the refinement of Ideal) and common/ (what several models share) are on the library path.
Deadlock checking is off: a state where nothing more happens is legitimate (a request finished, every shard with a
node and the faults spent).

A run comes out as its line has it if it ends the same: "holds", with as many distinct states, or with the property
named violated (of a property of Ideal's TLC tells the module alone: "Ideal"). A line may say that its configuration
was not run to the end: then it is stopped after as long as it was, and told as unfinished, which is no pass. Of a
world the actions that were never taken are named too: what never happens is not checked.
Exits 0 if all came out as their lines have it, 1 if one did not, 3 if there is no line for it, 4 if nothing is wrong
but something is unfinished.

TLC runs at low priority on the CPUs in TLC_CPUS (a list such as 0-3,8; by default all that this process may run on),
a worker each; where several run at once, two CPUs a run. TLC_HEAP is its heap. TLA_JAR is TLC itself (tla2tools.jar;
by default where the Dockerfile puts it)."""

import hashlib
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from typing import NoReturn

SPEC = Path(__file__).resolve().parent
TABLE = SPEC / "expected.tsv"
FAST = 5  # seconds
BEGAN = time.monotonic()


@dataclass(frozen=True)
class Configuration:
    name: str  # <layer>/<model>/<kind>/<name>, as the table has it
    module: str  # the module it is checked on
    home: Path  # where that module is
    library: tuple[Path, ...]  # where the modules it stands on are looked for, after home


def cannot(why: str) -> NoReturn:
    print(f"run.py: {why}", file=sys.stderr)
    sys.exit(2)


def configuration(path: str) -> Configuration:
    """what a configuration is of, by where it is"""
    name = path.removesuffix(".cfg")
    kind, directory = Path(name).parent.name, Path(name).parent.parent
    models = sorted((SPEC / directory).glob("*.tla"))
    if kind not in ("worlds", "broken", "premises", "apart") or len(models) != 1:
        cannot(f"{name} is not <layer>/<model>/<worlds, broken, premises or apart>/<name>")
    module, home = models[0].stem, SPEC / directory
    if kind != "worlds":
        module, home = f"{module}Broken", home / "broken"
    if not (SPEC / f"{name}.cfg").is_file() or not (home / f"{module}.tla").is_file():
        cannot(f"no {name}.cfg, or no {module}.tla for it")
    return Configuration(name, module, home, (SPEC / directory, SPEC / "observed/ideal", SPEC / "common"))


def modules(module: str, places: tuple[Path, ...]) -> Iterator[Path]:
    """the files of the modules that one stands on, itself among them"""
    for place in places:
        file = place / f"{module}.tla"
        if not file.is_file():
            continue
        yield file
        for line in file.read_text(errors="replace").splitlines():
            if line.startswith("EXTENDS"):
                names = line.removeprefix("EXTENDS").replace(",", "").split()
            else:
                names = re.findall(r".*INSTANCE +([A-Za-z]+)", line)
            for name in names:
                yield from modules(name, places)
        return


def text(c: Configuration) -> str:
    """what is checked, as a number: the configuration and its modules, their comments left out. The modules go in the
    order of their files' names, so that the number does not depend on how they are found"""
    files = sorted({f"{file.name} {file}": file for file in modules(c.module, (c.home, *c.library))}.items())
    whole = b"".join(file.read_bytes() for file in (SPEC / f"{c.name}.cfg", *(file for _, file in files)))
    whole = re.sub(rb"\(\*.*?\*\)", b"", whole, flags=re.S)
    whole = re.sub(rb"\\\*.*", b"", whole)
    whole = re.sub(rb"[ \t]+$", b"", whole, flags=re.M)
    whole = re.sub(rb"\n+", b"\n", whole)
    return hashlib.sha256(whole).hexdigest()[:10]


def table() -> tuple[list[str], dict[str, list[str]]]:
    """expected.tsv: its comment, and each configuration's line as its fields"""
    lines = TABLE.read_text().splitlines()
    rows = [line.split("\t") for line in lines if not line.startswith("#")]
    return [line for line in lines if line.startswith("#")], {row[0]: row for row in rows}


def cpus() -> list[int]:
    """the CPUs that TLC runs on"""
    if "TLC_CPUS" not in os.environ:
        return sorted(os.sched_getaffinity(0))
    ranges = [r.split("-") for r in os.environ["TLC_CPUS"].split(",")]
    return [cpu for r in ranges for cpu in range(int(r[0]), int(r[-1]) + 1)]


def tlc(c: Configuration, options: list[str], seconds: int | None, work: str) -> list[str]:
    """TLC's output on a configuration, said as it comes; after that many seconds it is stopped"""
    jar = os.environ.get("TLA_JAR", "/opt/tla/tla2tools.jar")
    if not Path(jar).is_file():
        cannot(f"no TLC at {jar} (TLA_JAR)")
    on = cpus()
    os.sched_setaffinity(0, on)
    os.nice(19)
    command = ["java", f"-Xmx{os.environ.get('TLC_HEAP', '8g')}", "-XX:+UseParallelGC"]
    command += [f"-DTLA-Library={':'.join(map(str, c.library))}", "-cp", jar, "tlc2.TLC", "-workers", str(len(on))]
    command += ["-deadlock", "-noGenerateSpecTE", "-metadir", f"{work}/states", "-config", str(SPEC / f"{c.name}.cfg")]
    try:
        java = subprocess.Popen(
            [*command, *options, f"{c.module}.tla"],
            cwd=c.home,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
    except FileNotFoundError:
        cannot("no java to run TLC with")
    stop = threading.Timer(seconds or 0, java.terminate)
    if seconds is not None:
        stop.start()
    log = []
    assert java.stdout is not None
    for line in java.stdout:
        print(line, end="", flush=True)
        log.append(line.rstrip("\n"))
    java.wait()
    stop.cancel()
    return log


def last(pattern: str, log: list[str]) -> str | None:
    """what the last line of the log that has the pattern has in its place"""
    found = [m[1] for line in log if (m := re.match(pattern, line))]
    return found[-1] if found else None


def result(log: list[str]) -> str:
    """how a run ended: the property violated, "holds", or "unfinished" """
    for line in log:
        violated = re.match(r".*(?:Invariant|[Pp]roperty) ([A-Za-z0-9_]+) (?:is|was) violated", line) or re.match(
            r".*property line .* of module ([A-Za-z]+) is violated", line
        )
        if violated:
            return violated[1]
    return "holds" if any("No error has been found" in line for line in log) else "unfinished"


def never_taken(log: list[str]) -> list[str]:
    """the actions that the last coverage statistics of a run count no step of"""
    begins = max((i for i, line in enumerate(log) if "The coverage statistics" in line), default=0)
    taken: dict[str, int] = {}
    for line in log[begins:]:
        if m := re.match(r"<([A-Za-z0-9_]+).* line .*>: [0-9]+:([0-9]+)$", line):
            taken[m[1]] = taken.get(m[1], 0) + int(m[2])
    return sorted(action for action, steps in taken.items() if steps == 0)


def one(path: str, options: list[str]) -> int:
    """runs a configuration, and holds what comes of it against its line"""
    c = configuration(path)
    world = not c.module.endswith("Broken")
    if world and "-coverage" not in options:
        options = [*options, "-coverage", "1"]
    line = table()[1].get(c.name)
    _, want, want_states, _, seconds, _ = line or [""] * 6
    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="tlc-") as work:
        log = tlc(c, options, int(seconds) if want == "unfinished" else None, work)
    came, states, depth = result(log), None, None
    # (how many states were found before a failure differs from run to run)
    if came in ("holds", "unfinished"):
        states = (last(r".* ([0-9,]+) distinct states found", log) or "").replace(",", "") or None
        depth = last(r".*depth of the complete state graph search is ([0-9]+)", log)
    took = int(time.monotonic() - began)
    print(f"run.py: line: {c.name}\t{came}\t{states or '-'}\t{depth or '-'}\t{took}\t{text(c)}")
    if world and (never := never_taken(log)):
        print(f"run.py: never taken: {c.name}: {' '.join(never)}")

    if line is None:
        print(f"run.py: NO LINE for {c.name}: {came} {states or ''}")
        return 3
    if came == "unfinished" and want == "unfinished":
        print(f"run.py: unfinished: {c.name}: stopped after {seconds} s and {states or 'no'} states, nothing violated")
        return 4
    if came == want and (came != "holds" or states == want_states):
        print(f"run.py: as expected: {c.name}: {came} {states or ''}")
        return 0
    print(f"run.py: NOT AS EXPECTED: {c.name}: {came} {states or ''}, and not {want} {want_states}")
    return 1


def listed(under: str, within: float = 1e6) -> list[str]:
    """the configurations of the table under a path that take no longer than so many seconds, the longest first"""
    rows = [row for row in table()[1].values() if row[0].startswith(under) and float(row[4]) <= within]
    return [row[0] for row in sorted(rows, key=lambda row: (float(row[4]), row[0]), reverse=True)]


def changed(names: list[str]) -> list[str]:
    """of these configurations, those that were checked on another text than today's"""
    rows = table()[1]
    return [name for name in names if text(configuration(name)) != rows[name][5]]


def many(under: str, within: float, only_changed: bool, write: bool) -> int:
    """runs several at once: those under a path that take no longer than so many seconds, all of them or the changed,
    and has the table take what came out, or not"""
    if not listed(under):
        print(f"run.py: expected.tsv has nothing under {under}", file=sys.stderr)
        return 2
    names = listed(under, within)
    if only_changed:
        names = changed(names)
    on = cpus()
    lanes = max(1, len(on) // 2)
    free: SimpleQueue[int] = SimpleQueue()
    for lane in range(lanes):
        free.put(lane)
    said: list[str] = []
    telling = threading.Lock()

    def tell(lines: list[str]) -> None:
        with telling:
            said.extend(lines)
            for line in lines:
                print(line, flush=True)

    def run(name: str) -> list[str]:
        lane = free.get()
        mine = ",".join(str(cpu) for cpu in on[lane::lanes][:2])
        env = {"TLC_HEAP": "4g", **os.environ, "TLC_CPUS": mine}
        ran = subprocess.run(
            [sys.executable, __file__, name], env=env, capture_output=True, text=True, errors="replace", check=False
        )
        free.put(lane)
        lines = (ran.stdout + ran.stderr).splitlines()
        told = [line for line in lines if re.match("run.py: (as|NO|never|unfinished)", line)]
        tell(told or [f"run.py: NOT RUN: {name}"])
        return [line.removeprefix("run.py: line: ") for line in lines if line.startswith("run.py: line: ")]

    with ThreadPoolExecutor(lanes) as pool:
        came = [line for lines in pool.map(run, names) for line in lines]
    # what the table has and the disk has not, and the other way round
    on_disk = {file.relative_to(SPEC).as_posix() for file in SPEC.rglob("*.cfg")}
    in_one = {f"{name}.cfg" for name in listed(under)} ^ {name for name in on_disk if name.startswith(under)}
    tell([f"run.py: NOT IN BOTH: {name}" for name in sorted(in_one)])
    if write:
        comment, rows = table()
        lines = {name: "\t".join(row) for name, row in rows.items()} | {line.split("\t")[0]: line for line in came}
        TABLE.write_text("\n".join([*comment, *sorted(lines.values())]) + "\n")
    wrong = sum(line.startswith("run.py: NO") for line in said)
    unfinished = sum(line.startswith("run.py: unfinished") for line in said)
    as_expected = sum(line.startswith("run.py: as expected") for line in said)
    took = int(time.monotonic() - BEGAN)
    print(f"run.py: {as_expected} as expected, {wrong} not, {unfinished} unfinished, in {took} s")
    return 1 if wrong else 4 if unfinished else 0


def main(arguments: list[str]) -> int:
    match arguments:
        case ["--fast" | "--all" | "--within" as which, *rest]:
            within = {"--fast": float(FAST), "--all": 1e6}.get(which) or float(rest.pop(0))
            only_changed = rest[:1] == ["--changed"]
            rest = rest[1:] if only_changed else rest
            write = rest[:1] == ["--write"]
            rest = rest[1:] if write else rest
            return many(rest[0] if rest else "", within, only_changed, write)
        case ["--changed", *rest]:
            for name in changed(listed(rest[0] if rest else "")):
                print(name)
            return 0
        case [path, *options] if not path.startswith("-"):
            return one(path, options)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
