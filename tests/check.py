#!/usr/bin/env python3
"""tests/check.py [--quick] [--model] [--local] [-P N] <name> [<base dir>]: the whole check of a change, run inside the
container from anywhere (it works from the repository's root). Output under runs/check/<name>/; one line a
step on stdout; exit 0 only if every step passed.
  --quick:  a change's check in a few minutes, between whole ones: build/ built on as it is (not from empty), ctest,
            the simulation's small runs in place of its standard outputs (small: tests/simulations.py small into
            runs/check/<name>/small/, each run meeting its own verdict; with <base dir>, another quick check's
            small/ or another batch's out dir, each output the same as the base's, byte for byte; after its line, how
            fast the recoveries went, part by part, beside the base's), work, layers, scale, units, shape,
            numbers, pytests, ruff, format and types. No mutants, no tidy, no sanitizers, no emulator's
  build     build/ made again from empty: it must build with no warning
  ctest     the unit tests and the simulation's scenarios
  sims      the simulation's 14 standard outputs (tests/simulations.py outputs, N at once, 6 unless given), into
            runs/check/<name>/sim/: each meeting its own verdict (a random set none with a problem, the suite every
            scenario as predicted, a run ok with no problem); with <base dir> (another check's sim/, or another
            batch's out dir), each the same as the base's, byte for byte (jobs names the binary: not compared)
  work      what a simulation charges a core for an input of each kind is what the protocol's work on one counts
            to, within a tenth, on the layouts whose numbers they are (tests/simulations.py work, into
            runs/check/<name>/work/; about five minutes, beside the steps after the build)
  mutants   the checks catch a protocol broken on purpose (tests/mutations/): the simulator built with
            broken_protocol.patch; the suite's two requesters of one number (u12) must not be as predicted, and the
            oracle must say that a request stands still; and with nothing lost, that a node is idle with all its
            next step takes. The protocol's unit tests built with broken_resources.patch: the test of what a
            downlink is asked for at once, the one of what a datagram has room for, and the two of what is read for
            others class by class, must fail. The same tests and the simulator built with
            broken_snapshot_log.patch, the tests with broken_snapshot_partial_sums.patch: the test of each half of
            what a node waits for before it installs a snapshot must fail, and where a node is sent to a stage
            whose log it has a part of (the suite's s9) the oracle must say that a KV cache includes a step its log
            is not whole through.
            The simulator built with broken_storage_order.patch, broken_extra_copies.patch and
            broken_first_class.patch, each by itself: where a shard's nodes are wiped, the oracle must say that they
            loaded, or pulled, its weights too slowly. And built with broken_backoff.patch: the oracle must name a
            value that a node stopped asking for
  tidy      the C++'s static checks (.clang-tidy, and tests/.clang-tidy for the tests), by clang-tidy over every
            source file: none reports (a few minutes)
  tsan      the runtime's unit tests built with ThreadSanitizer (-DSANITIZE=thread, in runs/check/<name>/tsan): they
            pass, and no data race is reported among a node's threads
  asan      every part's unit tests built with AddressSanitizer and UndefinedBehaviorSanitizer (-DSANITIZE=address,
            in runs/check/<name>/asan): they pass, and neither reports
  layers    each #include along the C++'s layers: the model and the protocol apart, the model's, the protocol's
            and the simulator's files each on those below it; and each import along the Python's packages
            (tests/layers.py)
  macros    each macro of the C++ listed with its reason, one of three, and none besides (tests/macros.py,
            tests/macros.tsv); in the quick check too
  scale     each use of the number of nodes in the protocol, and each walk of a table with an entry a node, listed
            with when it runs, none in a message's, a question's or a tick's work but those listed as owed
            (tests/scale_bounds.py, tests/scale_bounds.tsv, tests/scale_tables.tsv)
  units     who touches whose fields in the protocol, by clang's syntax tree, against the table of its units: each
            unit's fields written by its own functions, what a function touches of another unit in its unit's reads
            or writes, no bundle of references, what a decision does that nothing takes back in its one place; what
            today's code owes the table listed there, a list that only shrinks (tests/units.py, tests/units.tsv)
  shape     how the protocol's code is written, in six numbers (functions of many parameters, long, deeply nested,
            or that only hand a call on; callbacks; the class Node's members), each made of what shape.out lists:
            said, never judged, so always a PASS (tests/shape.py)
  numbers   the model's code: every module of it runs and prints each number its write-up cites as cited
            (tests/cited_numbers.py, on build/'s programs)
  ruff      the Python's lint
  format    the Python laid out as ruff format lays it out, and the C++ as clang-format 21.1.8 does (.clang-format;
            uvx fetches that version at its first use, into its own cache: the container has no clang-format)
  types     the types of the Python's packages, by mypy (pyproject.toml)
  pytests   the Python's unit tests
The Python runs in the environment as it is (.venv, made once by `uv sync` with every group's tools): no step
syncs it, and each step finds the repository's packages in this tree, from the directory it runs in.
  emucheck  the emulator's check of its reference config (emulator/cluster/config.py, wan32())
  emu       the emulator's standard outputs (tests/emulator_outputs.py: its layouts, what it does to the kernel
            bringing configs up and down, launch's command lines, its command line's output, experiments.run's
            placement and plans), into runs/check/<name>/emu/: with <base dir>, each the same as the emu/ beside
            it, byte for byte
  --model:  model_check, the model against llama.cpp's reference outputs, bit for bit (a few minutes)
  --local:  five runs of the runtime's processes on this host (local-a to -e), each giving the
            reference's tokens; local-a's nodes with the least memory the plan fits (--node-mem fits); in local-d
            shard 0's nodes die and so do those that would go to it holding the tables, so a node without them goes,
            and a node's log must say it read the tables' rows from the nodes that hold them (11 nodes, 6 killed: the
            five that live on are one a shard and one more; one request);
            in local-e, with a snapshot of the KV cache after every eighth step, both of shard 0's nodes die, and a
            node's log must say it made its KV cache from a snapshot: the one node to spare, which stores shard 0
            too and pulled its snapshots from the two;
            and local-wrong: the nodes built with broken_sums.patch, and that run must fail, its tokens not the
            reference's"""

import os
import re
import resource
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIMULATIONS = [sys.executable, "tests/simulations.py"]
# the suite's cluster (simulator/scenarios/suite.cpp): shard 4 is nodes 4 and 13
SUITE = "--stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 4 --shards-per-node 3 --n-gen 40"
UNIT_TESTS = ["protocol-tests", "model-tests", "planning-tests", "runtime-tests", "simulator-tests", "common-tests"]
CPP = "common|device|model|protocol|planning|simulator|runtime|experiments|formulas|tests"
CAUGHT = (
    "a request of a number another has too never done, a step not begun, a link down asked past its places, a datagram"
    " filled past its room, what is read for others with one room or one copy for every class, a snapshot installed"
    " past the log, a load or a first copy behind what is less urgent, and a silent node asked too seldom, told"
)


def run(out, *commands, cwd=ROOT, append=False):
    """runs the commands one after another until one fails, what they write into a file; how the last one ended"""
    with open(out, "a" if append else "w") as output:
        for command in commands:
            ended = subprocess.run(command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT, check=False).returncode
            if ended != 0:
                break
    return ended


def lines_of(file):
    return Path(file).read_text(errors="replace").splitlines() if Path(file).exists() else []


def last_of(file, prefix=""):
    return (lines_of(file) or [""])[-1].removeprefix(prefix)


def has(file, pattern):
    """how many lines of a file have the pattern"""
    return sum(re.search(pattern, line) is not None for line in lines_of(file))


def differing(base, mine, but=None):
    """the outputs (*.txt) of one of two batches that are not the other's, byte for byte, lines that begin with `but`
    left out"""

    def output(file):
        return [line for line in lines_of(file) if not line.startswith(but)] if but else file.read_bytes()

    names = sorted({file.name for folder in (base, mine) for file in folder.glob("*.txt")})
    return [
        n for n in names if not ((base / n).exists() and (mine / n).exists() and output(base / n) == output(mine / n))
    ]


def most_times_due(events, part):
    """of a run's parts of this kind (its `part` events), whether the one that took longest over its due time took more
    than 1.05 times it (over) or not (as-due); none: the run has no such part. Within 5% a measured time counts as the
    one that was due"""
    found, most = False, 0.0
    for line in lines_of(events):
        fields = line.split()
        if len(fields) >= 6 and fields[2] == "part" and fields[3] == f'name="{part}"':
            found, took, due = True, float(fields[4].split("=")[1]), float(fields[5].split("=")[1])
            if due > 0:
                most = max(most, took / due)
    return "none" if not found else "over" if most > 1.05 else "as-due"


class Check:
    def __init__(self, name, base, quick, at_once):
        self.out, self.base, self.quick, self.at_once = Path("runs/check") / name, base, quick, at_once
        self.failed, self.built = False, False
        shutil.rmtree(self.out, ignore_errors=True)
        self.out.mkdir(parents=True)

    def say(self, step, passed, seen=""):
        """a step's line: its name, PASS or FAIL, what was seen"""
        self.note(f"{step:<9} {'PASS' if passed else 'FAIL'} {seen}")
        self.failed = self.failed or not passed

    def note(self, line):
        print(line, flush=True)
        with open(self.out / "summary", "a") as summary:
            summary.write(line + "\n")

    def by_exit(self, step, *command):
        """a step that passes when its command ends with 0"""
        ended = run(self.out / f"{step}.out", command)
        self.say(step, ended == 0, "" if ended == 0 else f"exit {ended} ({self.out}/{step}.out)")

    def by_last_line(self, step, prefix, *command, needs_build=False, with_line=False):
        """a step that passes when its command ends with 0, and says its last line"""
        if needs_build and not self.built:
            return self.say(step, False, "not built")
        file = self.out / f"{step}.out"
        ended = run(file, command)
        why = f"exit {ended}" + (f": {last_of(file, prefix)}" if with_line else "")
        self.say(step, ended == 0, last_of(file, prefix) if ended == 0 else f"{why} ({file})")

    # build: from an empty build/ (--quick: on as it is), no warning (the compiler's or CMake's)
    def build(self):
        if not self.quick:
            shutil.rmtree("build", ignore_errors=True)
        file = self.out / "build.out"
        ended = run(file, ["cmake", "-S", ".", "-B", "build"], ["cmake", "--build", "build", "-j16"])
        warnings = has(file, "(?i)warning")
        self.built = ended == 0
        if ended != 0:
            self.say("build", False, f"exit {ended} ({file})")
        else:
            self.say("build", warnings == 0, f"{warnings} lines with a warning ({file})" if warnings else "0 warnings")

    def ctest(self):
        if not self.built:
            return self.say("ctest", False, "not built")
        file = self.out / "ctest.out"
        ended = run(file, ["ctest", "--output-on-failure"], cwd="build")
        passed = "\n".join(line for line in lines_of(file) if "tests passed" in line)
        self.say("ctest", ended == 0, passed if ended == 0 else f"exit {ended} ({file})")

    def simulations(self, step, folder, batch, but=None):
        """a batch of the simulator's runs (tests/simulations.py): each judged by what it wrote, and against the
        base's, the outputs alone"""
        if not self.built:
            return self.say(step, False, "not built")
        file, mine = self.out / f"{step}.out", self.out / folder
        base = ["--base", str(self.base)] if self.base and batch == "small" else []
        ended = run(file, [*SIMULATIONS, batch, "-P", str(self.at_once), *base, "build/simulate", str(mine)])
        differ = differing(self.base, mine, but) if self.base else []
        if ended != 0:
            self.say(step, False, f"{last_of(file)} ({file})")
        elif not self.base:
            self.say(step, True, f"{last_of(file)}, no base to compare with")
        elif not differ:
            self.say(step, True, f"{last_of(file)}, the same as {self.base}")
        else:
            self.say(step, False, f"not the same as {self.base}: {' '.join(differ)}")

    def mutant(self, name, patch, *programs):
        """the source as checked (the working tree's files, tracked and new ones not ignored; third_party/ linked) under
        <out>/<name>/src with the patch applied, those programs built in <out>/<name>/build; <out>/<name>/bin is build/
        with those programs the mutant's. None when the patch does not apply or they do not build"""
        folder = (self.out / name).resolve()
        listed = subprocess.run(
            ["git", "ls-files", "-z", "-co", "--exclude-standard"], stdout=subprocess.PIPE, text=True, check=True
        )
        for file in filter(os.path.lexists, listed.stdout.split("\0")[:-1]):
            (folder / "src" / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, folder / "src" / file, follow_symlinks=False)
        (folder / "src/third_party").symlink_to(ROOT / "third_party")
        with open(patch) as change:
            patched = subprocess.run(
                ["patch", "-p1", "-d", folder / "src"], stdin=change, capture_output=True, text=True, check=False
            )
        (folder / "patch.out").write_text(patched.stdout + patched.stderr)
        built = ["cmake", "--build", folder / "build", "-j16", "--target", *programs]
        configured = ["cmake", "-S", folder / "src", "-B", folder / "build"]
        if patched.returncode != 0 or run(folder / "build.out", configured, built) != 0:
            return None
        ours = {
            file.name: file for file in Path("build").resolve().iterdir() if file.is_file() and os.access(file, os.X_OK)
        }
        (folder / "bin").mkdir()
        for name, file in (ours | {program: folder / "build" / program for program in programs}).items():
            (folder / "bin" / name).symlink_to(file)
        return folder / "bin"

    def mutants(self):
        if not self.built:
            return self.say("mutants", False, "not built")
        out, missed = self.out, []

        def built(name, *programs):
            """a mutant's programs; when it does not build, that is what was missed"""
            folder = "mutant-" + name
            programs_in = self.mutant(folder, f"tests/mutations/broken_{name.replace('-', '_')}.patch", *programs)
            if programs_in is None:
                missed.append(f"{name}-not-built")
            return programs_in

        def must(holds, what):
            if not holds:
                missed.append(what)

        def unit_tests_failing(name, *tests):
            if mutant := built(name, "protocol-tests"):
                run(out / f"mutant-{name}.out", [mutant / "protocol-tests"])
                for test in tests:
                    must(has(out / f"mutant-{name}.out", f"^FAILED {test}$"), test)

        protocol = self.mutant("mutant-protocol", "tests/mutations/broken_protocol.patch", "simulate")
        if protocol is None:
            return self.say("mutants", False, f"the mutant not built ({out}/mutant-protocol)")
        run(out / "mutant-ties.out", [protocol / "simulate", "--suite", "--only", "u12"])
        ties = has(out / "mutant-ties.out", "1 scenarios, 1 not as predicted") and has(
            out / "mutant-ties.out", ": it stands still"
        )
        must(ties, "ties")
        # a run of the suite's cluster with nothing lost, which must end with that problem
        idle = run(out / "mutant-idle.out", [protocol / "simulate", *SUITE.split()])
        must(idle != 0 and has(out / "mutant-idle.out", "a node idle with its next step's inputs"), "idle")
        unit_tests_failing(
            "resources",
            "node_backfills_its_log_with_the_provider_slots_its_weights_leave",
            "roster_as_many_as_fit",
            "reads_for_peers_a_full_quota_does_not_block_another_priority",
            "reads_for_peers_holds_a_value_for_each_priority_apart",
        )
        # a snapshot installed where the log is not whole: each half of what it waits for broken apart
        if mutant := built("snapshot-log", "protocol-tests", "simulate"):
            run(out / "mutant-snapshot-log.out", [mutant / "protocol-tests"])
            test = "lane_installs_no_snapshot_past_the_shared_values_of_its_log"
            must(has(out / "mutant-snapshot-log.out", f"^FAILED {test}$"), test)
            stage = out / "mutant-snapshot-stage.out"
            run(stage, [mutant / "simulate", "--suite", "--only", "s9"])
            told = has(stage, "1 scenarios, 1 not as predicted") and has(stage, "its KV cache includes step")
            must(told, "snapshot-stage")
        unit_tests_failing("snapshot-partial-sums", "lane_installs_no_snapshot_past_its_partial_sums_of_the_handoff")
        # what is less urgent served before what is more: the part of the recovery that it holds up takes more than was
        # due, as the same run whole does not. No run fails for it, since what the part is due is an average
        # (simulator/oracle/recovery_part.h); the two runs' records tell it
        wiped = f"{SUITE} --storage-mbs 4 --fault wipe:4,13@10-11"
        # four of a shard's nodes wiped at once, and two others left with its weights
        left_with_two = (
            "--stages 2 --shards-per-stage 2 --replication 4 --extra-nodes 0 --shards-per-node 2 --n-gen 40"
            " --fault kill:2,6,10,3,7,11@10 --fault wipe:1,5,9,13@12-13"
        )
        held_up = {"storage_order": ("loaded", wiped), "extra_copies": ("pulled", left_with_two)}
        held_up["first_class"] = ("pulled", left_with_two)
        for name, (part, options) in held_up.items():
            mutant = self.mutant(f"mutant-{name}", f"tests/mutations/broken_{name}.patch", "simulate")
            if mutant is None:
                missed.append(f"{name}-not-built")
                continue
            for which, simulate in (("whole", Path("build/simulate")), ("mutant", mutant / "simulate")):
                events = out / f"{which}-{name}.events"
                run(out / f"{which}-{name}.out", [simulate, *options.split(), "--events", events])
            whole = most_times_due(out / f"whole-{name}.events", part)
            must(whole == "as-due" and most_times_due(out / f"mutant-{name}.events", part) == "over", name)
        # an unanswered ask repeated a failure timeout later, then two, and no sooner once its node is heard: the
        # oracle must name a value that a node stopped asking for. Other asks soon take the value's place (the next
        # node of the round, another holder), so few runs have a wait long enough to be seen: of 120 seeds 21, of
        # these 40 five. The program as it is has none in them (the small runs hard-1 and hard-21)
        if mutant := built("backoff", "simulate"):
            run(out / "mutant-backoff.out", [mutant / "simulate", *"--random 40 --first 1 --each --hard".split()])
            silent = has(out / "mutant-backoff.out", "PROBLEM: .* has asked node [0-9]* for nothing in ")
            must(silent, "backoff")
        self.say(
            "mutants", not missed, CAUGHT if not missed else f"not reported: {' '.join(missed)} ({out}/mutant-*.out)"
        )

    def sanitized(self, which, folder, *programs):
        """those programs built with a sanitizer (the top CMakeLists.txt's SANITIZE) in <out>/<folder>; whether they
        built"""
        into = self.out / folder
        configure = ["cmake", "-S", ".", "-B", into, f"-DSANITIZE={which}"]
        return run(f"{into}.build.out", configure, ["cmake", "--build", into, "-j16", "--target", *programs]) == 0

    def statics(self):
        """tidy and the sanitizers"""
        out = self.out
        if not self.built:
            for step in ("tidy", "tsan", "asan"):
                self.say(step, False, "not built")
            return
        # every source file of the C++, by the command it is compiled with (build/compile_commands.json)
        tidy = ["run-clang-tidy-21", "-p", "build", "-quiet", "-j", "16", rf"^{ROOT}/({CPP})/.*\.cpp$"]
        ended, reports = run(out / "tidy.out", tidy), has(out / "tidy.out", " (warning|error): ")
        files = has(out / "tidy.out", r"^\[")
        if ended == 0 and reports == 0:
            self.say("tidy", True, f"{files} files, 0 reports")
        else:
            self.say("tidy", False, f"exit {ended}, {reports} reports ({out}/tidy.out)")

        # ThreadSanitizer needs the address space laid out its way; where it is not, it starts the program again with
        # the randomization off, which the container's sandbox refuses. So the tests are started until the layout
        # suits it
        if not self.sanitized("thread", "tsan", "runtime-tests"):
            self.say("tsan", False, f"not built ({out}/tsan.build.out)")
        else:
            for _ in range(100):
                ended = run(out / "tsan.out", [out / "tsan/runtime-tests"])
                if not has(out / "tsan.out", "unable to disable ASLR"):
                    break
            reports = has(out / "tsan.out", "WARNING: ThreadSanitizer")
            seen = f"{last_of(out / 'tsan.out')}, no data race" if ended == 0 else f"exit {ended}, {reports} reports"
            self.say("tsan", ended == 0, seen if ended == 0 else f"{seen} ({out}/tsan.out)")

        if not self.sanitized("address", "asan", *UNIT_TESTS):
            self.say("asan", False, f"not built ({out}/asan.build.out)")
        else:
            file = out / "asan.out"
            ended = run(file, ["ctest", "-R", "tests$", "-j", "6", "--output-on-failure"], cwd=out / "asan")
            passed = "\n".join(line for line in lines_of(file) if "tests passed" in line)
            self.say("asan", ended == 0, passed if ended == 0 else f"exit {ended} ({out}/asan.out)")

    def work(self, counting):
        if counting is None:
            return self.say("work", False, "not built")
        file = self.out / "work.out"
        ended = counting.wait()
        failed = next((line for line in lines_of(file) if line.startswith("FAILED")), f"exit {ended}")
        self.say("work", ended == 0, last_of(file) if ended == 0 else f"{failed} ({file})")

    def emulator(self):
        out = self.out
        self.by_exit("emucheck", "uv", "run", "-m", "emulator", "check")
        # the emulator's standard outputs, against the base check's (the emu/ beside its sim/) when there is one
        ended = run(out / "emu.out", ["uv", "run", "python", "tests/emulator_outputs.py", out / "emu"])
        base = self.base.parent / "emu" if self.base else None
        made = "\n".join(lines_of(out / "emu.out"))
        if ended != 0:
            self.say("emu", False, f"exit {ended} ({out}/emu.out)")
        elif base is None or not base.is_dir():
            self.say("emu", True, f"{made}, no base to compare with")
        elif run(out / "emu.diff", ["diff", "-r", base, out / "emu"]) == 0:
            self.say("emu", True, f"{made}, the same as {base}")
        else:
            files = has(out / "emu.diff", "^diff|^Only")
            self.say("emu", False, f"not the same as {base}: {files} files ({out}/emu.diff)")

    def local_run(self, step, says, prompts, arguments):
        """a run of the prompts (a request each) passes when it exits 0 and says PASS: every request got the
        reference's tokens; and when `says` is not empty, a node's log has that event (its kind, and values it carries:
        common/line.py), what the run is there to show"""
        if not self.built:
            return self.say(step, False, "not built")
        file = self.out / f"{step}.out"
        layout = "--stages 2 --shards-per-stage 2"
        ended = run(file, ["uv", "run", "-m", "experiments.run", *f"{layout} {prompts} --n-gen 32 {arguments}".split()])
        passed = [line for line in lines_of(file) if line.startswith("PASS: ")]
        if ended != 0 or not passed:
            return self.say(step, False, f"exit {ended} ({file})")
        folder = Path(passed[0].split()[1])
        logs = sorted(folder.glob("node*.log"))
        if says and run(os.devnull, ["uv", "run", "-m", "common.line", *says.split(), *logs]) != 0:
            return self.say(step, False, f"no node's log has the event: {says} ({folder})")
        self.say(step, True, passed[0])

    def local(self):
        out = self.out
        two = "--prompt p0 --prompt long0:150"
        self.local_run("local-a", "", two, "--replication 2 --node-mem fits")
        self.local_run("local-b", "", two, "--replication 2 --fault kill:1@2 --fault restart:1@6 --fault stop:5@3-5")
        self.local_run("local-c", "", two, "--nodes 9 --fault kill:1@2 --storage-mbs 200")
        # local-d moves a node to shard 0, which it pulls of the one node left that holds it: a shard of 2 x 2 is 5 GB,
        # which a device's 20 Mbit would take half an hour to bring. Its links here are nearly the fastest whose
        # sockets' buffers fit the device's OS image's 4 MiB (what a link carries in two ticks, planning/sockets.h: 743
        # Mbit of 11 nodes); the weights come at some 16 MB/s, by what is asked at a time, and the run takes six
        # minutes
        fast = "--up-mbit 700 --down-mbit 700"
        killed = " ".join(f"--fault kill:{node}@2" for node in (0, 4, 8, 5, 9, 7))
        self.local_run(
            "local-d", "loaded rows=remote", "--prompt p0", f"--nodes 11 --shards-per-node 2 {fast} {killed}"
        )
        # local-e: nodes 0, 1, 4 and 5 store shards 0 and 1, nodes 2 and 3 the last stage's two. With 0 and 4 gone, node
        # 5 alone has another node on its shard, so it goes to shard 0. A token takes some 0.2 s at local-d's links: at
        # 6 s node 5 has long pulled the snapshot of step 7, and the 64 tokens are not all out
        snapshots = f"--nodes 6 --shards-per-node 2 --n-gen 64 --set snapshot_every=8 {fast}"
        self.local_run("local-e", "installed", "--prompt p0", f"{snapshots} --fault kill:0@6 --fault kill:4@6")
        if not self.built:
            return self.say("local-wrong", False, "not built")
        mutant = self.mutant("mutant-sums", "tests/mutations/broken_sums.patch", "compute-node")
        if mutant is None:
            return self.say("local-wrong", False, f"the mutant not built ({out}/mutant-sums)")
        file = out / "local-wrong.out"
        wrong = f"--bin {mutant} --stages 2 --shards-per-stage 2 --prompt p0 --n-gen 32"
        ended = run(file, ["uv", "run", "-m", "experiments.run", *wrong.split()])
        # its requester's tokens against what the run said they were to be, by the run's own record
        failed = [Path(line.split()[1]) for line in lines_of(file) if line.startswith("FAIL: ")]
        if ended == 0 or not failed or not (failed[0] / "requester0.log").exists():
            return self.say("local-wrong", False, f"not a run with an answer of its own (exit {ended}, {file})")
        run(out / "local-wrong.verdict", ["uv", "run", "-m", "experiments.record.verdict", failed[0]])
        answers = next((line for line in lines_of(out / "local-wrong.verdict") if line.startswith("  answers ")), "")
        if " broken " in answers:
            tokens = re.sub(r"^ *answers +broken +[0-9]+ +", "", answers)
            self.say("local-wrong", True, f"broken sums caught: {tokens}")
        else:
            seen = answers or "no verdict"
            self.say("local-wrong", False, f"broken sums not caught: no token is another ({failed[0]}: {seen})")


def main(arguments):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.environ["UV_NO_SYNC"] = "1"
    flags = {"--quick": False, "--model": False, "--local": False}
    at_once, names = 6, []
    while arguments:
        argument = arguments.pop(0)
        if argument in flags:
            flags[argument] = True
        elif argument == "-P":
            at_once = int(arguments.pop(0))
        elif argument.startswith("-"):
            print(f"check.py: unknown option {argument}", file=sys.stderr)
            return 2
        else:
            names.append(argument)
    if len(names) not in (1, 2):
        print("usage: tests/check.py [--quick] [--model] [--local] [-P N] <name> [<base dir>]", file=sys.stderr)
        return 2
    base = Path(names[1]).resolve() if len(names) == 2 else None
    if base and not base.is_dir():
        print(f"check.py: {base}: no such directory", file=sys.stderr)
        return 2
    os.chdir(ROOT)
    quick = flags["--quick"]
    check = Check(names[0], base, quick, at_once)
    out = check.out

    check.build()
    counting = None
    if check.built:
        with open(out / "work.out", "w") as output:
            work = [*SIMULATIONS, "work", "build/simulate", str(out / "work")]
            counting = subprocess.Popen(work, stdout=output, stderr=subprocess.STDOUT)
    check.ctest()
    if quick:
        check.simulations("small", "small", "small")
        for line in lines_of(out / "small/pace"):
            check.note(f"          {line}")
    else:
        check.simulations("sims", "sim", "outputs", but="protocol-cost")
        check.mutants()
        check.statics()
    check.work(counting)

    python = ("uv", "run", "python")
    check.by_last_line("layers", "layers: ", *python, "tests/layers.py")
    check.by_last_line("macros", "macros: ", "uv", "run", "-m", "tests.macros")
    check.by_last_line("scale", "scale_bounds: ", *python, "tests/scale_bounds.py")
    check.by_last_line("units", "units: ", *python, "tests/units.py", with_line=True)
    # shape: said and not judged, a PASS even when the numbers could not be read
    with open(out / "shape.err", "w") as errors:
        shape = subprocess.run(
            [*python, "tests/shape.py", "--list", out / "shape.out"],
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            check=False,
        )
    numbers = f"{shape.stdout.strip().removeprefix('shape: ')} ({out}/shape.out)"
    check.say(
        "shape", True, numbers if shape.returncode == 0 else f"not read: exit {shape.returncode} ({out}/shape.err)"
    )
    check.by_last_line("numbers", "cited_numbers: ", *python, "tests/cited_numbers.py", needs_build=True)
    # the Python's unit tests: a few seconds, and what they test (the plans' budgets, the formulas, the runs' tools)
    # changes with the C++'s numbers, so the quick check runs them too
    ended = run(out / "pytests.out", ["uv", "run", "-m", "unittest", "discover", "-p", "test_*.py"])
    ran = "\n".join(line for line in lines_of(out / "pytests.out") if line.startswith("Ran "))
    check.say("pytests", ended == 0, ran if ended == 0 else f"exit {ended} ({out}/pytests.out)")
    check.by_exit("ruff", "uv", "run", "ruff", "check")
    cpp = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "*.cpp", "*.h"], stdout=subprocess.PIPE, text=True, check=True
    )
    clang_format = ["uvx", "clang-format@21.1.8", "--dry-run", "-Werror", *cpp.stdout.split()]
    ended = run(out / "format.out", ["uv", "run", "ruff", "format", "--check"])
    ended = run(out / "format.out", clang_format, append=True) or ended
    check.say("format", ended == 0, "" if ended == 0 else f"exit {ended} ({out}/format.out)")
    check.by_exit("types", "uv", "run", "mypy")

    if not quick:
        check.emulator()
    if flags["--model"]:
        if check.built:
            check.by_exit("model", "uv", "run", "-m", "experiments.llama.model_check")
        else:
            check.say("model", False, "not built")
    if flags["--local"]:
        check.local()
    return 1 if check.failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
