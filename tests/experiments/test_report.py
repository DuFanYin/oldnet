"""experiments.run's report from a run directory's files: on made-up files with what the run saw, --report on
runs of runs/runtime/ against the summary.txt they wrote, word for word, and a run from before the processes wrote
events, which is not read.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import contextlib
import io
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from common import line
from experiments.record import verdict
from experiments.run import RUNS, cli
from experiments.run.logs import counts_of
from experiments.run.report import (
    Still,
    core_lines,
    device_time,
    find_delayed_tokens,
    report,
    stood_still,
    verdict_lines,
)
from experiments.run.seen import Seen, load, save

RUNS_TRIED = ()  # none yet: a run recorded as they are now goes here
# a node's counts lines: two as a node wrote them, the steps' made up
NET = (
    "   {t:.3f} node {i}: counts net in_udp=28825 in_bytes=82097080 out_udp=50609 out_bytes=138457881 lost=0 "
    "lost_at_buffer=0 in_unknown=0"
)
PROTOCOL = (
    "   {t:.3f} node {i}: counts protocol moves=0 datagrams_in=23224 "
    "datagrams_out=12330 bytes_out=5549480 pieces_in=15064 pieces_unused=106"
)
STEPS = (
    "   {t:.3f} node {i}: counts steps decode_steps=3 decode_compute_ns=300000000 decode_allreduce_ns=150000000 "
    "decode_cpu_ns=0 decode_late_ns=10000000 prompt_steps=1 prompt_tokens=4 prompt_compute_ns=400000000 "
    "prompt_allreduce_ns=100000000 prompt_cpu_ns=0 prompt_late_ns=0"
)


def seen_of(**values):
    """what a run of one stage of two shards on two nodes saw, all as it should be but for the values given"""
    return Seen(
        **{
            **dict(
                command="experiments.run --stages 1",
                stages=1,
                shards_per_stage=2,
                nodes=2,
                prompts=["p0"],
                emulate="duo256m",
                stops=False,
                cuts=[],
                events=[{"t": 0.0, "e": "run", "version": line.VERSION}],
                took=3.0,
                pending=[],
                crashed=[],
                oom=[],
                unanswered=[],
                container_oom=0,
                tasks=0,
                left={"after": 1.0, "nodes": 2, "held": []},
                started=[[0, 1], [1, 1]],
                network=None,
                noise=[],
                lines=[],
                memory={"most": [], "first": [], "reset": [], "cg_peak": [], "cg_stall": [], "cgroups": False},
            ),
            **values,
        }
    )


class MadeUp(unittest.TestCase):
    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)

            def counts(t, i):
                return "\n".join(x.format(t=t, i=i) for x in (NET, PROTOCOL, STEPS)) + "\n"

            (d / "node0.log").write_text(
                "     0.100 node 0: assigned shard=0 was=-1\n"
                + counts(9.0, 0)
                + '     1.000 node 0: loaded shard=0 first=0 last=1 head_lo=0 head_hi=0 bytes=107374182 rows="nowhere" '
                "s=2.000\n"
            )
            # a node a check failed at, and that went to another shard
            (d / "node1.log").write_text(
                '     1.000 node 1: wrong text="partial sum"\n'
                + counts(4.0, 1)
                + "     1.500 node 1: assigned shard=0 was=1\n"
            )
            (d / "prompt0.txt").write_text("7 8 9 10\n")
            (d / "reference0.txt").write_text("1 2 3\n")
            (d / "budget.txt").write_text("")
            (d / "requester0.log").write_text(
                "\n".join(
                    [
                        line.write(2.0, "requester 2", "request", requester=2, tokens=3, prompt=4),
                        *(
                            line.write(t, "requester 2", "token", requester=2, request=1, n=n, value=n)
                            for n, t in enumerate((3.0, 3.5, 4.0), 1)
                        ),
                    ]
                )
                + "\n"
            )
            save(
                seen_of(
                    pending=[(5.0, "kill", 1)],
                    crashed=[1],
                    unanswered=[1],
                    started=[(0, 1), (1, 2)],
                    noise=[{"tag": "requests", "other_cpu": 0.01, "threads": []}],
                ),
                d,
            )
            ok, lines, counts = report(load(d), d)
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("request 1 (4 prompt tokens, p0): same; first token after 1000 ms, then 0.50 s a token", text)
        self.assertIn("  shards assigned 1\n", text)
        self.assertIn("checks that failed at the nodes: 1 (first: node 1 at 1.000 s: partial sum)", text)
        self.assertIn("nodes that ended by themselves: [1]", text)
        self.assertIn("nodes that did not write their counts when asked at the end (theirs below are older): 1", text)
        self.assertIn("node 1: \n", text + "\n")  # restarted, no shard lines: its line all the same
        self.assertIn("faults that never happened (the requests ended first): kill:1@5", text)
        self.assertIn("padding slept, woken after the work was due: 0.02 s of 1.4 s computing", text)
        self.assertIn("sent, all nodes: 276.9 MB in 101218 datagrams, dropped going out 0\n", text)
        self.assertIn(
            "the protocol, all nodes: datagrams in 46448, out 24660 (11.1 MB); pieces in 30128, unused 212", text
        )
        self.assertIn("  == CPU busy outside the node cgroups", text)
        # the verdict is the record's: a check failed; and this one's record does not say what it was to give
        self.assertIn("  the record's verdict, checks: broken: node 1 at 1.000 s: partial sum\n", text)
        self.assertIn("  the record's verdict, answers: unknown: ", text)
        self.assertTrue(lines[-1].startswith("FAIL: ") and lines[-1].endswith("(3.0 s of requests)"))
        self.assertEqual(counts[0]["decode_steps"], 3)

    def test_a_run_passes_by_the_rules_of_its_record(self):
        ok = [verdict.Rule("answers", verdict.OK, 1), verdict.Rule("finished", verdict.OK, 1)]
        slow = verdict.Rule("recoveries", verdict.BROKEN, 1, "request 1 from 7.557 s stood for 352.9 s")
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(verdict, "verdict") as rules:
            # a rule that the record cannot tell does not fail a run; one that is broken does, a recovery over the
            # plan's bound as any other
            rules.return_value = [*ok, verdict.Rule("released", verdict.UNKNOWN, 0, "no node said what it held")]
            self.assertEqual(
                verdict_lines(Path(d)), (True, ["  the record's verdict, released: unknown: no node said what it held"])
            )
            rules.return_value = [*ok, slow]
            self.assertEqual(
                verdict_lines(Path(d)),
                (False, ["  the record's verdict, recoveries: broken: request 1 from 7.557 s stood for 352.9 s"]),
            )
            # what a real run always says of itself has to be known
            rules.return_value = [ok[0], verdict.Rule("finished", verdict.UNKNOWN, 0, "the run does not say")]
            self.assertFalse(verdict_lines(Path(d))[0])

    def test_core(self):
        """what the device's core was charged: the kernel's work on the datagrams and the protocol's by its
        instructions, summed over the nodes; nothing for a run of no device, or of nodes that charged none"""
        core = (
            "    20.000 node {i}: counts core core_in=10 core_in_ns=240000 core_out=20 core_out_ns=210000 "
            "core_work_ns=1500000000 core_instructions=500000000 core_waited=3 core_wait_most_ns=2500000 "
            "core_held=4 core_late=1 core_late_ns=300000 core_behind_ns=0 core_held_most_bytes=2400\n"
        )
        counts = {i: counts_of(line.read_all(core.format(i=i))) for i in (0, 1)}
        self.assertEqual(
            core_lines(counts, "duo256m"),
            [
                "  the device's core: 3.0 s charged (the kernel's: 20 datagrams in, 40 out, 0.0 s; the protocol's work "
                "3.0 s, 1.00 G instructions); the protocol's events that waited for it 6 (the longest 2.5 ms); "
                "datagrams held until it had sent them 8 (at most 2 KB a node), left later than it had 2 "
                "(0.6 ms in all)"
            ],
        )
        self.assertEqual(core_lines(counts, ""), [])
        self.assertEqual(core_lines({0: counts_of(line.read_all(NET.format(t=1.0, i=0)))}, "duo256m"), [])

    def test_a_run_recorded_otherwise(self):
        """it has no seen.json, or one of other fields or of other events: not read, and --report says so"""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.assertIsNone(load(d))
            (d / "seen.json").write_text(json.dumps({"events": ["  every node ready after 4.0 s"], "argv": []}))
            self.assertIsNone(load(d))
            save(seen_of(events=[{"t": 0.0, "e": "run", "version": line.VERSION - 1}]), d)
            self.assertIsNone(load(d))
            with self.assertRaisesRegex(SystemExit, "its report is the summary.txt it wrote"):
                cli.report_dir(d)
            save(seen_of(), d)
            self.assertEqual(load(d), seen_of())


class Regenerated(unittest.TestCase):
    """--report on runs of this host, against their summary.txt: the same report, word for word, from the same
    files and seen.json. Runs whose processes wrote their lines as they do now (common/line.h); one not here is
    skipped."""

    def check(self, name):
        d = RUNS / name
        if not (d / "summary.txt").exists():
            self.skipTest(f"no {d}")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "summary-report.txt"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli.report_dir(d, out)
            new = out.read_text()
        old = (d / "summary.txt").read_text()
        self.assertEqual(rc, 0 if old.splitlines()[-1].startswith("PASS") else 1)
        self.assertEqual(old, new)

    def test_runs(self):
        for name in RUNS_TRIED:
            with self.subTest(run=name):
                self.check(name)

    def test_device_time(self):
        """the device's time held only with both the padding woken late and the loops behind within 1%; nothing
        for nodes that charge no core"""

        def node(behind_s, late_s, compute_s=10.0):
            return {
                "core_behind_ns": behind_s * 1e9,
                "prompt_late_ns": late_s * 1e9,
                "prompt_compute_ns": compute_s * 1e9,
            }

        on_time = device_time({0: node(0.2, 0.05), 1: node(0.4, 0.05)}, 50.0, rest=0.005)
        self.assertIn("0.60% of the 50.0 s of requests", on_time[0])
        self.assertIn("the most a node 0.80% (node 1); nodes over 1%: 0", on_time[0])
        self.assertTrue(on_time[1].startswith("  the device's time: held (padding woken late 0.50%, loops"))
        loops = device_time({0: node(0.2, 0.05), 1: node(1.0, 0.05)}, 50.0)
        self.assertIn("NOT held", loops[1])
        self.assertIn("nodes over 1%: 1", loops[0])
        woke = device_time({0: node(0.1, 0.3), 1: node(0.1, 0.0)}, 50.0, rest=0.015)
        self.assertIn("NOT held (padding woken late 1.50%", woke[1])
        edge = device_time({0: node(0.5, 0.2), 1: node(0.5, 0.0)}, 50.0, rest=0.01)  # 1.00% of each: still held
        self.assertTrue(edge[1].startswith("  the device's time: held"))
        # the host stood still once: the tokens that came of it named, the others' times the device's
        came = [(1, 10.0, [20.0, 30.0, 40.0, 50.0])]
        once = device_time({0: node(0.1, 0.6)}, 50.0, [Still(22.0, 29.0, 3, 0.6)], 0.001, came)
        self.assertIn(
            "stood still for the nodes that computed: 0.60 s in all, 1 times: 0.60 s at stage 3 between 22 "
            "and 29 s in the logs",
            once[0],
        )
        self.assertIn(
            "held but for tokens 2 of request 1 (padding woken late 0.10% but when the host stood still", once[2]
        )
        most = device_time({0: node(0.1, 0.6)}, 50.0, [Still(12.0, 38.0, 3, 0.6)], 0.001, came)
        self.assertIn("NOT held", most[2])
        self.assertEqual(device_time({0: {"prompt_compute_ns": 1e9}}, 50.0), [])
        self.assertEqual(device_time({0: node(0.1, 0.0)}, 0.0), [])

    def test_stood_still(self):
        """a stage's nodes late together are the host standing still once, however many they are, and when is what
        their lines have in common; what a node is late little by little is the rest"""

        def log(i, shard, *rows):
            return line.read_all(
                f"     0.500 node {i}: ready shard={shard}\n"
                + "".join(
                    f"   {t:.3f} node {i}: counts steps decode_steps=1 decode_compute_ns={c * 1e9:.0f} "
                    f"decode_late_ns={late * 1e9:.0f} prompt_compute_ns=0 prompt_late_ns=0\n"
                    for t, c, late in rows
                )
            )

        logs = {
            0: log(0, 5, (10.0, 1, 0.01), (20.0, 2, 0.71), (30.0, 3, 0.72)),  # shards 4 to 7: stage 1
            1: log(1, 6, (11.0, 1, 0.0), (21.0, 2, 0.69), (31.0, 3, 0.70)),
            2: log(2, 5, (12.0, 1, 0.0), (22.0, 2, 0.0), (32.0, 3, 0.0)),  # it did not compute then
            3: log(3, 9, (10.5, 1, 0.0), (20.5, 2, 0.0), (30.5, 3, 0.4))  # stage 2; then restarted
            + log(3, 9, (45.0, 1, 0.0)),
        }
        still, rest = stood_still(logs, 4)
        self.assertEqual(
            [(x.start, x.end, x.stage, round(x.s, 3)) for x in still], [(11.0, 20.0, 1, 0.7), (20.5, 30.5, 2, 0.4)]
        )
        self.assertAlmostEqual(rest, 0.03 / 10)
        came = [(1, 5.0, [12.0, 20.1, 20.4, 31.0]), (2, 31.0, [40.0])]
        self.assertEqual(find_delayed_tokens(still, came), [(1, 1), (1, 2), (1, 4)])


if __name__ == "__main__":
    unittest.main()
