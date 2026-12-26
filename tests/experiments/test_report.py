"""experiments.run's report from a run directory's files: on made-up files with a seen.json, and --report on
runs of runs/runtime/ against the summary.txt they wrote, word for word.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from experiments.run import RUNS, cli
from experiments.run.measure import counts_of
from experiments.run.report import Still, core_lines, device_time, held_up, report, stood_still

RUNS_TRIED = ()   # none yet: the counts were renamed after the last run (1213-135340-c30); the next run goes here
# a node's counts lines: two as a node wrote them, the steps' made up
NET = ("   {t} node {i}: counts net in_udp=28825 in_bytes=82097080 out_udp=50609 out_bytes=138457881 lost=0 "
       "lost_at_buffer=0 in_unknown=0")
PROTOCOL = ("   {t} node {i}: counts protocol recomputations=0 moves=0 take_overs=0 datagrams_in=23224 "
            "datagrams_out=12330 bytes_out=5549480 pieces_in=15064 pieces_unused=106")
STEPS = ("   {t} node {i}: counts steps decode_steps=3 decode_compute_ns=300000000 decode_allreduce_ns=150000000 "
         "decode_cpu_ns=0 decode_late_ns=10000000 prompt_steps=1 prompt_tokens=4 prompt_compute_ns=400000000 "
         "prompt_allreduce_ns=100000000 prompt_cpu_ns=0 prompt_late_ns=0")


class MadeUp(unittest.TestCase):
    def test_report(self):
        a = cli.options(["--stages", "1", "--P", "2", "--emulate", "duo256m", "--pad-sleep", "--cpus", "1-2",
                         "--fault", "kill:1@5"], checking=False)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            def counts(t, i):
                return "\n".join(x.format(t=t, i=i) for x in (NET, PROTOCOL, STEPS)) + "\n"

            # two checkpoints written: one name's bytes the same on two nodes, the other's not
            (d / "node0.log").write_text(counts(9.0, 0) + "   1.0 node 0: loaded shard 0 (layers 0-1, 0.10 GiB read) "
                                                          "in 2.0 s\n"
                                         "   2.0 node 0: checkpoint 0_1_3_1_0_2 (64 bytes, 00000000000000aa) written "
                                         "in 0.001 s, 0 waiting\n"
                                         "   2.1 node 0: checkpoint 0_1_3_1_0_18 (64 bytes, 00000000000000bb) written "
                                         "in 0.001 s, 0 waiting\n")
            (d / "node1.log").write_text("   1.0 node 1: WRONG partial sum\n" + counts(4.0, 1) +
                                         "   2.0 node 1: checkpoint 0_1_3_1_0_2 (64 bytes, 00000000000000aa) written "
                                         "in 0.001 s, 0 waiting\n"
                                         "   2.1 node 1: checkpoint 0_1_3_1_0_18 (64 bytes, 00000000000000cc) written "
                                         "in 0.001 s, 0 waiting\n")
            # the coordinator's lines, in the logs of the nodes that took its role: node 2's, then node 1's (the request
            # of requester 3, three nodes: the run's first)
            (d / "node2.log").write_text("   0.5 node 2: takes the coordinator's role over\n"
                                         "   1.5 node 2: assigned shard 1 (was 0)\n")
            (d / "node1.log").write_text((d / "node1.log").read_text() +
                                         "   2.5 node 1: takes the coordinator's role over\n"
                                         f"   3.0 node 1: request {a.N}/1: shard 0 stalled: attempt 1 from -1\n")
            (d / "requester0.out").write_text("tokens 1 2 3\nms 1000.0 1500.0 2000.0\n")
            seen = {"took": 3.0, "pending": [[5.0, "kill", 1]], "crashed": [1], "oom": [], "unanswered": [1],
                    "started": [[0, 1], [1, 2]], "memory": None, "noise": [{"tag": "requests", "other_cpu": 0.01,
                                                                           "threads": []}]}
            seen = json.loads(json.dumps(seen))
            ok, lines, counts = report(a, d, [[7, 8, 9, 10]], [[1, 2, 3]], seen)
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("request 1 (4 prompt tokens, p0): same; first token after 1000 ms, then 0.50 s a token", text)
        self.assertIn("recomputations 1\n", text)
        self.assertIn("the coordinator's role: taken by nodes 2, 1; shards assigned 1\n", text)
        self.assertIn("nodes' WRONG lines: 1 (first:    1.0 node 1: WRONG partial sum)", text)
        self.assertIn("checkpoints written: 4 of 2 names, 1 DIFFERENT between nodes (first: 0_1_3_1_0_18: 64 bytes "
                      "00000000000000bb on node 0; 64 bytes 00000000000000cc on node 1)", text)
        self.assertIn("nodes that ended by themselves: [1]", text)
        self.assertIn("nodes that did not write their counts when asked at the end (theirs below are older): 1", text)
        self.assertIn("node 1: \n", text + "\n")        # restarted, no shard lines: its line all the same
        self.assertIn("faults that never happened (the requests ended first): kill:1@5", text)
        self.assertIn("padding slept, woken after the work was due: 0.02 s of 1.4 s computing", text)
        self.assertIn("sent, all nodes: 276.9 MB in 101218 datagrams, dropped going out 0\n", text)
        self.assertIn("the protocol, all nodes: datagrams in 46448, out 24660 (11.1 MB); pieces in 30128, unused 212",
                      text)
        self.assertIn("  == CPU busy outside the node cgroups", text)
        self.assertTrue(lines[-1].startswith("FAIL: ") and lines[-1].endswith("(3.0 s of requests)"))
        self.assertEqual(counts[0]["decode_steps"], 3)

    def test_core(self):
        """what the device's core was charged: the kernel's work on the datagrams and the protocol's by its
        instructions, summed over the nodes; nothing for a run of no device, or of nodes that charged none"""
        core = ("   20.0 node {i}: counts core core_in=10 core_in_ns=240000 core_out=20 core_out_ns=210000 "
                "core_work_ns=1500000000 core_instructions=500000000 core_waited=3 core_wait_most_ns=2500000 "
                "core_held=4 core_late=1 core_late_ns=300000 core_behind_ns=0 core_held_most_bytes=2400\n")
        counts = {i: counts_of(core.format(i=i)) for i in (0, 1)}
        self.assertEqual(core_lines(counts, "duo256m"), [
            "  the device's core: 3.0 s charged (the kernel's: 20 datagrams in, 40 out, 0.0 s; the protocol's work "
            "3.0 s, 1.00 G instructions); the protocol's events that waited for it 6 (the longest 2.5 ms); datagrams "
            "held until it had sent them 8 (at most 2 KB a node), left later than it had 2 (0.6 ms in all)"])
        self.assertEqual(core_lines(counts, None), [])
        self.assertEqual(core_lines({0: counts_of(NET.format(t=1.0, i=0))}, "duo256m"), [])


class Regenerated(unittest.TestCase):
    """--report on runs of this host, against their summary.txt: the same report, word for word, from the same
    files and seen.json. Runs whose nodes wrote their counts as they do now (runtime/log.h); one not here is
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
        for nodes that charge no core (runs before core_behind_ns too)"""
        def node(behind_s, late_s, compute_s=10.0):
            return {"core_behind_ns": behind_s * 1e9, "prompt_late_ns": late_s * 1e9,
                    "prompt_compute_ns": compute_s * 1e9}

        held = device_time({0: node(0.2, 0.05), 1: node(0.4, 0.05)}, 50.0, True, rest=0.005)
        self.assertIn("0.60% of the 50.0 s of requests", held[0])
        self.assertIn("the most a node 0.80% (node 1); nodes over 1%: 0", held[0])
        self.assertTrue(held[1].startswith("  the device's time: held (padding woken late 0.50%, loops"))
        loops = device_time({0: node(0.2, 0.05), 1: node(1.0, 0.05)}, 50.0, True)
        self.assertIn("NOT held", loops[1])
        self.assertIn("nodes over 1%: 1", loops[0])
        woke = device_time({0: node(0.1, 0.3), 1: node(0.1, 0.0)}, 50.0, True, rest=0.015)
        self.assertIn("NOT held (padding woken late 1.50%", woke[1])
        edge = device_time({0: node(0.5, 0.2), 1: node(0.5, 0.0)}, 50.0, True, rest=0.01)    # 1.00% of each: still held
        self.assertTrue(edge[1].startswith("  the device's time: held"))
        # the host stood still once: the tokens that came of it named, the others' times the device's
        came = [(1, 10.0, [20.0, 30.0, 40.0, 50.0])]
        once = device_time({0: node(0.1, 0.6)}, 50.0, True, [Still(22.0, 29.0, 3, 0.6)], 0.001, came)
        self.assertIn("stood still for the nodes that computed: 0.60 s in all, 1 times: 0.60 s at stage 3 between 22 "
                      "and 29 s in the logs", once[0])
        self.assertIn("held but for tokens 2 of request 1 (padding woken late 0.10% but when the host stood still",
                      once[2])
        most = device_time({0: node(0.1, 0.6)}, 50.0, True, [Still(12.0, 38.0, 3, 0.6)], 0.001, came)
        self.assertIn("NOT held", most[2])
        self.assertEqual(device_time({0: {"prompt_compute_ns": 1e9}}, 50.0, True), [])
        self.assertEqual(device_time({0: node(0.1, 0.0)}, None, True), [])

    def test_stood_still(self):
        """a stage's nodes late together are the host standing still once, however many they are, and when is what
        their lines have in common; what a node is late little by little is the rest"""
        def log(i, shard, *rows):
            return f"   0.500 node {i}: ready on shard {shard}\n" + "".join(
                f"   {t:.3f} node {i}: counts steps decode_steps=1 decode_compute_ns={c * 1e9:.0f} "
                f"decode_late_ns={late * 1e9:.0f} prompt_compute_ns=0 prompt_late_ns=0\n" for t, c, late in rows)

        logs = {0: log(0, 5, (10.0, 1, 0.01), (20.0, 2, 0.71), (30.0, 3, 0.72)),     # shards 4 to 7: stage 1
                1: log(1, 6, (11.0, 1, 0.0), (21.0, 2, 0.69), (31.0, 3, 0.70)),
                2: log(2, 5, (12.0, 1, 0.0), (22.0, 2, 0.0), (32.0, 3, 0.0)),        # it did not compute then
                3: log(3, 9, (10.5, 1, 0.0), (20.5, 2, 0.0), (30.5, 3, 0.4)) +       # stage 2; then started again
                   log(3, 9, (45.0, 1, 0.0))}
        still, rest = stood_still(logs, 4)
        self.assertEqual([(x.start, x.end, x.stage, round(x.s, 3)) for x in still],
                         [(11.0, 20.0, 1, 0.7), (20.5, 30.5, 2, 0.4)])
        self.assertAlmostEqual(rest, 0.03 / 10)
        came = [(1, 5.0, [12.0, 20.1, 20.4, 31.0]), (2, 31.0, [40.0])]
        self.assertEqual(held_up(still, came), [(1, 1), (1, 2), (1, 4)])


if __name__ == "__main__":
    unittest.main()
