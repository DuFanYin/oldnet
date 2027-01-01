"""The course of a run (experiments.run.cli, run): its processes started, faults done to them, their counts asked for,
all ended, and the report made of what they wrote. The programs are made up (PROGRAM): they say what a node and a
requester say, and serve no request; the emulated run's processes run on this host, its namespaces and cgroups left out.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from emulator.kernel import launch
from emulator.lifecycle import Emulation, cluster_of
from experiments.run import cli, host, launchers, references
from experiments.run.calibration import Costs
from experiments.run.seen import load

PROGRAM = """#!{python}
import pathlib, signal, sys, time
name = pathlib.Path(sys.argv[0]).name
opt = dict(zip(sys.argv[1:], sys.argv[2:]))
if name == "model-info":
    print("splits: 0\\nfigures: F_ms 100 T_ms 50 logs_token_bytes 1000\\nstage_bytes: running 1048576 peak 2097152")
    print("recovery: detect_s 0.700 pull_s 2.000 max_pulls 1 load_s 1.000 token_s 0.200 chunk_s 0.400")
    sys.exit()
if name == "model-check":
    pathlib.Path(opt["--gen"]).write_text("prompt 5 6\\n1\\n2\\n3\\n")
    sys.exit()
plan = dict(line.split(" ", 1) for line in pathlib.Path(opt["--plan"]).read_text().splitlines())
def say(who, what):
    print(f"{{(time.monotonic_ns() - int(plan['log_t0'])) / 1e9:.3f}} {{who}} {{opt['--id']}}: {{what}}", flush=True)
if name == "requester":
    say("requester", f"request requester={{opt['--id']}} tokens=3 prompt=2")
    for token in (1, 2, 3):
        time.sleep(0.2)
        say("requester", f"token requester={{opt['--id']}} request=1 n={{token}} value={{token}}")
    say("requester", f"done requester={{opt['--id']}} request=1 tokens=3")
    sys.exit()
def counts(*_):
    say("node", "counts protocol datagrams_in=4 datagrams_out=5 bytes_out=6 pieces_in=7 pieces_unused=0")
    say("node", "counts held held_requests=0 held_kv_caches=0")
    say("node", "counts link out_bytes=6 out_udp=5 lost=0 lost_at_buffer=0")
    say("node", "counts steps {steps}")
signal.signal(signal.SIGUSR1, counts)
say("node", "ready shard=0")
while True:
    time.sleep(1)
"""
# as a node writes them (runtime/node/compute.cpp); these made-up nodes compute no step
STEPS = (
    "decode_steps=0 decode_tokens=0 decode_compute_ns=0 decode_allreduce_ns=0 decode_late_ns=0 "
    "prompt_steps=0 prompt_tokens=0 prompt_compute_ns=0 prompt_allreduce_ns=0 prompt_late_ns=0"
)


class Course(unittest.TestCase):
    def run_of(self, *args):
        """(the exit status, what the run saw, its directory's files, its summary) of a run of two shards"""
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as patches:
            d = Path(tmp)
            for name in ("compute-node", "requester", "model-check", "model-info"):
                (d / name).write_text(PROGRAM.format(python=sys.executable, steps=STEPS))
                (d / name).chmod(0o755)
            (d / "prompt.txt").write_text("5 6\n")
            (d / "model.gguf").write_text("")
            for patched in (
                mock.patch.object(cli, "RUNS", d / "runs"),
                mock.patch.object(cli, "end_on"),
                mock.patch.object(cli, "pin_runner", return_value="  here"),
                mock.patch.object(references, "RUN_REF", d / "ref"),
                mock.patch.object(host.os, "geteuid", return_value=0),
                mock.patch("os.chown"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                patches.enter_context(patched)
            status = cli.main(
                [
                    "--stages",
                    "1",
                    "--shards-per-stage",
                    "2",
                    "--bin",
                    tmp,
                    "--n-gen",
                    "3",
                    "--model",
                    str(d / "model.gguf"),
                    "--prompt",
                    str(d / "prompt.txt"),
                    *args,
                ]
            )
            [run] = (d / "runs").iterdir()
            self.assertEqual(cli.report_dir(run), status)
            self.assertEqual((run / "summary-report.txt").read_text(), (run / "summary.txt").read_text())
            return status, load(run), sorted(p.name for p in run.iterdir()), (run / "summary.txt").read_text()

    def test_on_the_host(self):
        """a node killed, and started again; another one's process gone for good is a fault, not a crash"""
        status, seen, files, said = self.run_of(
            "--replication", "2", "--fault", "wipe:1@0.1-0.2", "--fault", "kill:3@0.1"
        )
        self.assertEqual((status, seen.crashed, seen.unanswered, seen.pending), (0, [], [], []))
        self.assertEqual(seen.started, [[0, 1], [1, 2], [2, 1], [3, 1]])
        self.assertEqual([x["e"] for x in seen.events], ["run", "expected", "bound", "off", "off", "on", "end"])
        self.assertEqual((seen.events[0]["stops"], seen.events[2]["max_pulls"]), (0, 1))
        self.assertEqual(seen.left["held"], [])
        self.assertIn("request 1 (2 prompt tokens, ", said)
        self.assertIn("): same; first token after ", said)
        self.assertNotIn("the record's verdict", said)  # every rule ok
        self.assertIn("PASS: ", said.splitlines()[-1])
        self.assertEqual(
            {"counts.tsv", "plan.txt", "seen.json", "node3.log", "requester0.log", "budget.txt"} - set(files), set()
        )
        self.assertNotIn("requester0.out", files)

    def test_a_fault_too_late(self):
        """the requests end before a fault: the run did not test what it was asked to"""
        status, seen, _, said = self.run_of("--fault", "kill:1@60")
        self.assertEqual((status, seen.pending), (1, [[60.0, "kill", 1]]))
        self.assertEqual([x["kind"] for x in seen.events if x["e"] == "problem"], ["pending"])
        self.assertEqual([x["e"] for x in seen.events][-2:], ["problem", "end"])
        self.assertIn("the record's verdict, problems: broken: pending: 1 fault(s) never happened", said)
        self.assertIn("faults that never happened (the requests ended first): kill:1@60", said)

    def test_emulated(self):
        """with the network's readings and the host's noise, and a cut, which the emulator's router does"""
        cuts = []

        @contextlib.contextmanager
        def emulated(rec, config, log, holds):
            self.assertGreater(holds, 0)
            yield Emulation(cluster_of(config, "made up"), Path("/run"), [], None)

        def argv(cluster, node, cmd):
            return ["true"] if "--series-ms" in cmd else [str(c) for c in cmd]

        with (
            mock.patch.object(launchers.lifecycle, "emulated", emulated),
            mock.patch.object(launchers, "need_latency_probe"),
            mock.patch.object(launch, "argv", argv),
            mock.patch.object(launchers, "calibrate", return_value=Costs(3.5, ("product 1", "calibrated here"))),
            mock.patch.object(launchers.netns, "cut", lambda cluster, no, *_: cuts.append(("cut", no))),
            mock.patch.object(launchers.netns, "heal", lambda cluster, no, *_: cuts.append(("heal", no))),
        ):
            status, seen, files, said = self.run_of("--emulate", "duo256m", "--cpus", "1-2", "--fault", "cut:1@0.1-0.2")
        self.assertEqual((status, cuts, seen.cuts), (0, [("cut", 0), ("heal", 0)], ["1"]))
        self.assertEqual((seen.network, len(seen.noise)), ({"ends": 2, "received": 0}, 1))
        self.assertIn("its time reckoned at the clock its costs were measured at, 3.50 GHz", said)
        self.assertEqual({"network.json", "probes.tsv", "softirqs.tsv"} - set(files), set())


if __name__ == "__main__":
    unittest.main()
