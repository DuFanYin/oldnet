"""How fast the recoveries of a batch of simulated runs went: each part of one over the time it was due to take, over
all the runs, a line a part.

  uv run -m experiments.record.parts <dir> [<base dir>]      of every *.events in <dir>; beside another batch's

  replaced .. core-recovery   the parts that the simulator's oracle times (the run's `part` events; simulator/oracle/
                              recovery_part.h): what it took over what it was due to take by who used which link,
                              storage and core. `replaced` and `core-steady-share` are due at a bound, and a run with
                              one beyond it has a problem. The others are due an average, which one run says nothing
                              of: the batch is as due if the median of each is at most 1.05, the 5% within which a
                              measured time counts as the one that was due
  copies                      a run's pieces that came once more from a node an ask had gone from, over what such
                              nodes still had to send and the datagrams the network gave twice. Said only: nothing
                              keeps it below 1
  stalled                     each time a request stood still in a recovery, as the record tells it (experiments/
                              record/recoveries.py), over the most that the run's `bound` gives it: what the rule
                              `recoveries` holds to 1 (experiments/record/verdict.py)

Of each: how many, the median, nine in ten, the most, and where the most was. Then, of each part, how many the oracle
did not judge, and why (the runs' `unjudged` events). Then a line `NOT AS DUE` for each part due an average whose median
is over; it ends with 1 if there is one."""

import argparse
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments import record
from experiments.record.recoveries import recoveries
from experiments.record.verdict import stalls_timed

TIMED = (
    "replaced",
    "pulled",
    "loaded",
    "caught-up",
    "resumed",
    "prompt",
    "steady",
    "refilled",
    "core-steady",
    "core-steady-share",
    "core-recovery",
)
ROWS = (*TIMED, "copies", "stalled")
AVERAGES = tuple(row for row in TIMED if row not in ("replaced", "core-steady-share"))  # the others are due a bound
AS_DUE = 1.05  # a median of what was taken over what was due, up to which the batch counts as due
MIN_COUNT = 10  # of fewer parts the median says nothing


type Table = dict[str, list[tuple[float, float, str, int]]]  # by row: (ratio, when, file, seed)
type Unjudged = Counter[tuple[str, str]]  # by part and reason


def copies_of(run: record.Run) -> float | None:
    """the run's ratio of `copies`, as its requests were over (None: it does not say)"""
    last = {}  # by process: its last counts of the protocol by then
    process: dict[int, int] = {}  # by node: how many of its processes started
    for x in run.lines:
        if not x.speaker.startswith("node "):
            continue
        if x.kind == "start":
            process[x.number] = process.get(x.number, 0) + 1
        elif x.kind == "counts protocol" and x.time <= run.ended:
            last[x.number, process.get(x.number, 0)] = x.values
    if not last or "duplicated" not in run.end:
        return None
    again = sum(values.get("duplicate_pieces_after_switch", 0) for values in last.values())
    may = sum(values.get("pieces_left_in_flight", 0) for values in last.values()) + run.end["duplicated"]
    return again / max(may, 1)


def ratios_of(run: record.Run) -> list[tuple[str, float, float]]:
    """[(row, ratio, when)] of one run"""
    found = [
        (values["name"], values["took_s"] / values["due_s"], time) for time, values in run.parts if values["due_s"] > 0
    ]
    copies = copies_of(run)
    if copies is not None:
        found.append(("copies", copies, run.ended))
    if run.bound:
        found += [
            ("stalled", took / limit, stall.since) for _, stall, took, limit in stalls_timed(run, recoveries(run))
        ]
    return found


def ratios_in(path: Path) -> list[tuple[str, float, float, str, int]]:
    """[(row, ratio, when, the file's name, the run's seed)] of every run in one file"""
    return [
        (row, ratio, when, Path(path).stem, run.run.get("seed", ""))
        for run in record.runs_of(path)
        for row, ratio, when in ratios_of(run)
    ]


def unjudged_in(path: Path) -> Unjudged:
    found: Unjudged = Counter()
    for run in record.runs_of(path):
        found.update(run.unjudged)
    return found


def table_of(directory: str | Path, workers: int) -> Table:
    """{row: [(ratio, when, file, seed)], from the least}, of every *.events in the directory"""
    files = sorted(Path(directory).glob("*.events"))
    table: Table = {row: [] for row in ROWS}
    with ProcessPoolExecutor(workers) as pool:
        for found in pool.map(ratios_in, files):
            for row, ratio, when, file, seed in found:
                table.setdefault(row, []).append((ratio, when, file, seed))
    return {row: sorted(found) for row, found in table.items()}


def unjudged_of(directory: str | Path, workers: int) -> Unjudged:
    """of every *.events in the directory"""
    with ProcessPoolExecutor(workers) as pool:
        return sum(pool.map(unjudged_in, sorted(Path(directory).glob("*.events"))), Counter())


def numbers(found: Sequence[tuple[float, float, str, int]]) -> str:
    """how many, the median, nine in ten, the most"""
    n = len(found)
    if not n:
        return f"{0:6d} {'-':>7} {'-':>7} {'-':>7}"
    return f"{n:6d} {median_of(found):7.3f} {found[(9 * n + 9) // 10 - 1][0]:7.3f} {found[-1][0]:7.3f}"


def median_of(found: Sequence[tuple[float, float, str, int]]) -> float:
    return found[(len(found) + 1) // 2 - 1][0]


def not_as_due(table: Table) -> list[str]:
    """a line for each part due an average that the batch's runs took longer over, by their median"""
    return [
        f"NOT AS DUE  {row}: the median of {len(table[row])} is {median_of(table[row]):.3f}, {AS_DUE} at the most"
        for row in AVERAGES
        if len(table.get(row, [])) >= MIN_COUNT and median_of(table[row]) > AS_DUE
    ]


def lines_of(table: Table, base: Table | None = None) -> Iterator[str]:
    head = f"{'times due':<13} {'runs':>6} {'median':>7} {'9 in 10':>7} {'most':>7}"
    if base is not None:
        head += f"   the base: {'runs':>6} {'median':>7} {'9 in 10':>7} {'most':>7}"
    yield head + "   the most"
    for row in table:
        found = table[row]
        said = f"{row:<13} {numbers(found)}"
        if base is not None:
            said += f"             {numbers(base.get(row, []))}"
        yield said + (f"   at {found[-1][1]:.3f} s of {found[-1][2]}, seed {found[-1][3]}" if found else "   ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", help="a batch's: every *.events in it is read")
    parser.add_argument("base", nargs="?", help="another batch's directory, whose numbers go beside")
    parser.add_argument("-P", type=int, default=6, help="how many files are read at once")
    args = parser.parse_args()
    base = table_of(args.base, args.P) if args.base else None
    table = table_of(args.directory, args.P)
    for said in lines_of(table, base):
        print(said)
    for (part, reason), count in sorted(unjudged_of(args.directory, args.P).items()):
        print(f"not judged {count:5d}  {part}: {reason}")
    over = not_as_due(table)
    for said in over:
        print(said)
    sys.stdout.flush()
    sys.exit(1 if over else 0)


if __name__ == "__main__":
    main()
