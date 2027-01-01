#!/usr/bin/env python3
"""The simulator's batches of runs, each run judged by what it wrote. From the repository's root or anywhere:

  tests/simulations.py small [-P N] [--switches] [--base DIR] <simulate> <out dir> [simulate options]...
  tests/simulations.py outputs [-P N] <simulate> <out dir>
  tests/simulations.py work <simulate> <out dir>

A run is of one of three kinds, and passes as its kind does:

  a request       its program ends with 0, its last line says ok=1, and no line says PROBLEM
  random faults   0 of the seeds with a problem
  scenarios       0 not as predicted

Each line written is a run: "ok", or "FAILED" with what is wrong. A batch ends with 1 if a run failed, with 2 if it
could not run. N runs at once (6 unless given). <out dir> is made anew: a run's output is <run>.txt there, and jobs is
the commands run (it names the binary, so it is not one of the outputs).

small: the runs on small layouts, one to three minutes. On three stages of three shards (22 nodes): requests without a
fault, four with known faults and every node's log (one of them on 19 nodes, down to the fewest a request can end
with), random faults from 260 seeds, twenty of them with every optimization off and twenty with a snapshot of the KV
cache after every fourth step, twenty more with such snapshots in ranges of 64 KB (several a snapshot, where the others
have one), and the scenarios with their predictions (all but the one on the target layout, which outputs runs; every
scenario of simulator/scenarios/suite.cpp is in one of the groups run). On two and three stages of one shard: a request
each. Random faults from twenty seeds each on four stages of one shard, two of four, and two of two with five nodes a
shard. On two stages of one shard with 40 and 64 nodes a shard, more than a node looks at for a value: a request each,
half of the nodes killed and one wiped, or one wiped.
The options after <out dir> go to every run (--set kept_asks=0: the runs with an optimization switched off). --switches
runs it all with the defaults, with each optimization switched off alone, and with all of them off: the protocol's core
must end every request with the reference's tokens whatever is switched off, only later.
Every run writes its events (<out dir>/<run>.events), so that what is asked of a run afterwards is answered of its
record (experiments/record). Then how fast the recoveries went, of these records: each part of one over the time it
was due to take, over all the runs (experiments/record/parts.py); with --base DIR (another batch's <out dir>), beside
that one's. A part that is due an average fails no run; the batch fails if the runs' median of one is over what was
due (a line NOT AS DUE).

outputs: the simulation's 14 standard outputs, the runs whose output must not change in a change that keeps the
protocol's behaviour (byte for byte): the suite, seven random sets, three runs with every node's log, a request to the
end of the context (2048 positions), two on the target layout with the model's profile (640 nodes, a quarter of them
killed at random; 960, half). The last three also count the protocol's own work: past 10% of a device's core on
average, or an input's work grown a quarter from the first eighth of the tokens to the last, they fail (its lines,
protocol-cost ..., are the host's, not the run's: compared without them). The two large ones take the longest.

work: the runs on which the protocol's work is counted for what a simulation charges a core for an input of each kind
(InputInstructions): one for the small layouts, whose numbers are in simulator/model/fake_model.h, and one for each
profile, whose numbers are its work_* lines. Each is a request without a fault, with the host's performance counters,
and each must charge what it counts: every kind of input of which a hundred came, and a piece sent, within a tenth
(--charged-within). A piece of weights or tables comes in neither, so nothing here holds what one is charged.

  small   3 stages of 3 shards, two nodes a shard and four more, three shards in each storage (22 nodes)
  20x16   simulator/profiles/qwen4-20x16.txt, two nodes a shard and one more, 32 shards in each storage (641 nodes)

To count again, once the protocol does more or less on an input: take the numbers that the failed run's line gives
after "counted" (message, tick, call, piece_in, bulk_out, noted), put them where that run's numbers are, and run this
again, because what is charged moves the work a little. The runs go at once; the larger takes about five minutes."""

import re
import resource
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# the optimizations' switches (protocol/base/settings.h: each on by default, 0 switches it off)
SWITCHES = ("kept_asks", "allreduce_slices", "parity", "snapshot_every")
ALL_OFF = " ".join(f"--set {switch}=0" for switch in SWITCHES)

SMALL = "--stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 4"
PROFILED = "--extra-nodes 0 --shards-per-node 32 --profile simulator/profiles/qwen4-20x16.txt --n-gen 16 --prompt 7"


@dataclass(frozen=True)
class Run:
    name: str
    kind: str  # request, random or scenarios
    arguments: str  # the simulator's


def judged(run: Run, text: str, ended: int) -> tuple[str | None, str]:
    """what is wrong with a run, by its kind, and what it says of itself"""
    lines = text.splitlines()
    last = lines[-1] if lines else ""
    why = None
    match run.kind:
        case "request":
            problems = [line.split("PROBLEM:")[-1].strip() for line in lines if "PROBLEM" in line]
            if not last.startswith("simulation-result: "):
                why = "did not end with its result"
            elif problems:
                why = "; ".join(problems)
            elif not last.startswith("simulation-result: ok=1 "):
                why = "not ok"
            says = re.search(r"first=[0-9.]+ total=[0-9.]+ pause=[0-9.]+", last)
            said = says[0] if says else ""
        case "random":
            counts = [
                m[0]
                for line in lines
                if (m := re.match(r"random faults, seeds \d+ - \d+: \d+ of \d+ with a problem", line))
            ]
            said = counts[0] if counts else ""
            if not counts:
                why = "did not end with its count"
            elif ": 0 of " not in said:
                why = "seeds with a problem"
        case "scenarios":
            said = last
            count = re.fullmatch(r"(\d+) scenarios, (\d+) not as predicted", last)
            if not count:
                why = "did not end with its count"
            elif count[1] == "0":
                why = "no scenario run"
            elif count[2] != "0":
                why = ";".join(re.sub(r" +MISSED:", ":", line) for line in lines if " MISSED" in line)
    if why is None and ended != 0:
        why = f"ended with {ended}"
    return why, said


def batch(
    simulate: Path, out: Path, runs: list[Run], at_once: int, options: str = ""
) -> dict[str, tuple[str | None, str]]:
    """runs them into an out dir made anew, so many at once and the first first; {run: what is wrong with it, what it
    says}"""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    commands = {run.name: [str(simulate), *f"{run.arguments} {options}".split()] for run in runs}
    (out / "jobs").write_text(
        "".join(f"{shlex.join(command)} > {out}/{name}.txt 2>&1\n" for name, command in commands.items())
    )

    def one(run: Run) -> tuple[str | None, str]:
        with (out / f"{run.name}.txt").open("w") as output:
            ended = subprocess.run(commands[run.name], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=False)
        return judged(run, (out / f"{run.name}.txt").read_text(errors="replace"), ended.returncode)

    with ThreadPoolExecutor(at_once) as pool:
        return dict(zip((run.name for run in runs), pool.map(one, runs), strict=True))


def told(results: dict[str, tuple[str | None, str]]) -> list[str]:
    """a line a run"""
    return [
        f"ok      {name}  {said}" if why is None else f"FAILED  {name}: {why}" for name, (why, said) in results.items()
    ]


def small_runs(out: Path) -> list[Run]:
    # the scenarios' groups: the first letters of their names in the source, but the target layout's (q)
    suite = (ROOT / "simulator/scenarios/suite.cpp").read_text()
    groups = sorted(set(re.findall(r'\{ "([a-z])[a-z0-9]* ', suite)) - {"q"})
    if not groups:
        sys.exit("simulations.py: no scenarios found in simulator/scenarios/suite.cpp")
    s = f"{SMALL} --shards-per-node 3"
    # one shard a stage: a chain
    chain = "--shards-per-stage 1 --replication 2 --extra-nodes 2 --shards-per-node 2 --n-gen 4 --start 1"
    # the longest first: more nodes a shard than a node looks at for a value (Holders::max_candidates_looked_at)
    wide = "--stages 2 --shards-per-stage 1 --extra-nodes 0 --start 1 --shard-mb 64 --verbose"
    odd = ",".join(str(n) for n in range(7, 80, 2) if n != 11)
    half_gone = f"--n-gen 30 --seconds 300 --fault kill:{odd}@2 --fault wipe:11@6-8"
    runs = [
        Run("wide-half-gone", "request", f"{wide} --replication 40 --shards-per-node 1 {half_gone}"),
        Run("wide-half-gone-2", "request", f"{wide} --replication 40 --shards-per-node 2 {half_gone}"),
        Run(
            "wide-wiped-81",
            "request",
            f"{wide} --replication 64 --shards-per-node 1 --n-gen 20 --seconds 100 --fault wipe:81@3-5",
        ),
        Run(
            "wide-wiped-101",
            "request",
            f"{wide} --replication 64 --shards-per-node 1 --n-gen 20 --seconds 100 --fault wipe:101@3-5",
        ),
        *(Run(f"hard-{first}", "random", f"--random 20 --first {first} --hard --each") for first in range(1, 102, 20)),
        *(Run(f"plain-{first}", "random", f"--random 20 --first {first} --each") for first in range(3000, 3081, 20)),
        # ... on other layouts: two requests through a chain of four shards, four shards summing at once, five nodes a
        # shard; with every optimization off; and with snapshots taken
        Run(
            "four-stages",
            "random",
            "--random 20 --first 4000 --stages 4 --shards-per-stage 1 --requests 2 --every 5 --each",
        ),
        Run("four-shards", "random", "--random 20 --first 5000 --stages 2 --shards-per-stage 4 --each"),
        Run(
            "five-nodes",
            "random",
            "--random 20 --first 6000 --stages 2 --shards-per-stage 2 --replication 5 --extra-nodes 2 --each",
        ),
        Run("all-off", "random", f"--random 20 --first 7000 --hard --each {ALL_OFF}"),
        Run("snapshots", "random", "--random 20 --first 8000 --hard --each --set snapshot_every=4"),
        Run(
            "snapshot-ranges",
            "random",
            "--random 20 --first 9000 --hard --each --set snapshot_every=4 --set range_kb=64",
        ),
        *(Run(f"scenarios-{group}", "scenarios", f"--suite --only {group}") for group in groups),
        Run("start1", "request", f"{s} --n-gen 6 --start 1"),
        Run("start10", "request", f"{s} --n-gen 6 --start 10"),
        Run("prompt40", "request", f"{s} --n-gen 4 --start 10 --prompt 40"),
        Run("nofault", "request", f"{s} --n-gen 40 --verbose"),
        # a node restarted: left behind its shard's other node
        Run("behind", "request", f"{s} --n-gen 40 --fault restart:4@10-11 --seconds 300 --verbose"),
        # ... and then the fewest nodes a request can end with (19 nodes: two a shard and one more): a node of every
        # other shard killed, then node 18; ten are left, one a shard and the node left behind beside its shard's other
        Run(
            "edge",
            "request",
            "--stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 1 --shards-per-node 3 --n-gen 60"
            " --fault restart:4@10-11 --fault kill:9-12,14-17@30 --fault kill:18@45 --seconds 300 --verbose",
        ),
        Run("shard-lost", "request", f"{s} --n-gen 40 --fault kill:4@10 --fault kill:13@10 --verbose"),
        Run("cut", "request", f"{s} --n-gen 40 --fault cut:0-8,13@10-36 --verbose"),
        Run("chain2", "request", f"--stages 2 {chain}"),
        Run("chain3", "request", f"--stages 3 {chain}"),
    ]
    return [Run(run.name, run.kind, f"{run.arguments} --events {out}/{run.name}.events") for run in runs]


def small(simulate: Path, out: Path, at_once: int, options: str, base: Path | None) -> int:
    """the small runs with these options, into an out dir; how many failed, and parts not as due"""
    results = batch(simulate, out, small_runs(out), at_once, options)
    lines = told(results)
    print("\n".join(lines), flush=True)
    parts = [
        sys.executable,
        "-m",
        "experiments.record.parts",
        "-P",
        str(at_once),
        str(out),
        *([str(base)] if base else []),
    ]
    pace = subprocess.run(parts, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=False).stdout
    print(pace, end="")
    (out / "pace").write_text(pace)
    failed = sum(why is not None for why, _ in results.values())
    scenarios = sum(int(said.split()[0]) for _, said in results.values() if re.match(r"\d+ scenarios,", said))
    not_as_due = sum(line.startswith("NOT AS DUE") for line in pace.splitlines())
    total = f"{len(results)} runs ({scenarios} scenarios), {failed} failed, {not_as_due} parts not as due"
    total += f", with {options}" if options else ""
    print(total, flush=True)
    (out / "summary").write_text("\n".join([*lines, total]) + "\n")
    return failed + not_as_due


def switches(simulate: Path, out: Path, at_once: int, options: str, base: Path | None) -> int:
    settings = {"default": ("the defaults", ""), **{s: (f"{s} off", f"--set {s}=0") for s in SWITCHES}}
    settings["all"] = ("all off", ALL_OFF)
    failed = 0
    for folder, (label, off) in settings.items():
        print(f"== {label}", flush=True)
        failed += small(simulate, out / folder, at_once, f"{off} {options}".strip(), base / folder if base else None)
    print("every setting: nothing failed" if failed == 0 else "FAILED: see above")
    return failed


def outputs(simulate: Path, out: Path, at_once: int) -> int:
    few = f"{SMALL} --n-gen 40"
    runs = [
        Run("suite", "scenarios", "--suite"),
        Run("hard", "random", "--random 100 --first 1 --hard --each"),
        Run("long", "random", "--random 50 --first 1000 --long --each"),
        Run("plain", "random", "--random 50 --first 3000 --each"),
        Run("two", "random", "--random 50 --first 4000 --requests 2 --each"),
        Run("prefill", "random", "--random 50 --first 2000 --prefill --requests 3 --each"),
        Run("ar6", "random", "--random 50 --first 1 --hard --allreduces 6 --each"),
        Run("chunks", "random", "--random 50 --first 5000 --chunks --allreduces 6 --each"),
        Run("v1", "request", f"{few} --fault kill:4@10 --fault kill:13@10 --verbose"),
        Run(
            "v2",
            "request",
            f"{SMALL} --prompt 64 --n-gen 24 --requests 2 --loss 0.02 --fault restart:5@3-8 --fault cut:0-2@4-6"
            " --verbose",
        ),
        Run("v3", "request", f"{few} --fault cut:21@4 --fault stop:7@6-9 --verbose"),
        Run("context", "request", f"{SMALL} --prompt 64 --n-gen 1984 --protocol-cost 10"),
        Run(
            "n640-25",
            "request",
            f"--stages 20 --shards-per-stage 16 --replication 2 {PROFILED} --loss 0.001 --fault killrand:0.25@30"
            " --seed 1 --protocol-cost 10",
        ),
        Run(
            "n960-50",
            "request",
            f"--stages 20 --shards-per-stage 16 --replication 3 {PROFILED} --loss 0.001 --fault killrand:0.5@30"
            " --seed 2 --protocol-cost 10",
        ),
    ]
    results = batch(simulate, out, runs, at_once)
    print("\n".join(told(results)))
    unmet = [name for name, (why, _) in results.items() if why is not None]
    print(
        f"{len(results)} outputs, "
        + (f"their own verdicts not met: {' '.join(unmet)}" if unmet else "each meeting its own verdict")
    )
    return len(unmet)


def work(simulate: Path, out: Path) -> int:
    within = "--charged-within 10"
    runs = [
        Run("small", "request", f"{SMALL} --shards-per-node 3 --n-gen 40 {within}"),
        Run(
            "20x16",
            "request",
            "--stages 20 --shards-per-stage 16 --replication 2 --extra-nodes 1 --shards-per-node 32"
            f" --profile simulator/profiles/qwen4-20x16.txt --prompt 7 --n-gen 9 {within}",
        ),
    ]
    results = batch(simulate, out, runs, len(runs))
    lines = []
    for name, (why, _) in results.items():
        counts = re.search(r"\(ProtocolWork\): ([^;\n]*)", (out / f"{name}.txt").read_text(errors="replace"))
        counted = counts[1] if counts else ""
        lines.append(f"ok      {name}  {counted}" if why is None else f"FAILED  {name}: {why}; counted {counted}")
    print("\n".join(lines))
    (out / "summary").write_text("\n".join(lines) + "\n")
    failed = sum(why is not None for why, _ in results.values())
    if failed == 0:
        print(f"{len(runs)} runs charge what they count")
    return failed


def main(arguments: list[str]) -> int:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    which, at_once, every_switch, base = arguments.pop(0) if arguments else "", 6, False, None
    while arguments and arguments[0] in ("-P", "--switches", "--base"):
        match arguments.pop(0):
            case "-P":
                at_once = int(arguments.pop(0))
            case "--switches":
                every_switch = True
            case "--base":
                base = Path(arguments.pop(0)).resolve()
    if which not in ("small", "outputs", "work") or len(arguments) < 2 or (which != "small" and len(arguments) > 2):
        print("\n\n".join(__doc__.split("\n\n")[:2]), file=sys.stderr)
        return 2
    simulate, out, options = Path(arguments[0]).resolve(), Path(arguments[1]).resolve(), " ".join(arguments[2:])
    if not simulate.is_file():
        print(f"simulations.py: {simulate}: not a program", file=sys.stderr)
        return 2
    match which:
        case "small":
            failed = (switches if every_switch else small)(simulate, out, at_once, options, base)
        case "outputs":
            failed = outputs(simulate, out, at_once)
        case _:
            failed = work(simulate, out)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
