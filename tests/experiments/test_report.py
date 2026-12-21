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
from experiments.run.report import core_lines, device_time, report

RUNS_TRIED = ()   # none yet: the counts were renamed after the last run (1213-135340-c30); the next run goes here
# a node's counts lines: two as a node wrote them, the steps' made up
NET = ("   {t} node {i}: counts net in_udp=28825 in_bytes=82097080 out_udp=50609 out_bytes=138457881 lost=0 "
       "lost_at_buffer=0")
PROTOCOL = ("   {t} node {i}: counts protocol pushed=3418 pushed_bytes=75466008 pushed_late=9 "
            "pushed_late_bytes=753828 shown_late=2 pushed_late_all=0 "
            "answered=805 answered_bytes=16277748 checkpoints_pushed=0 checkpoints_pushed_bytes=0 "
            "checkpoints_answered=0 checkpoints_answered_bytes=0 kv_caches_given=2 kv_caches_given_bytes=39569132 "
            "pulls=374 pulls_at_once=9 pulled_partials=354 pulled_inputs=0 pulled_tokens=20 asked=93 "
            "asked_say=43 pulled_pieces=281 repaired=0 repaired_bytes=0 bulk_asks=0 "
            "partials_whole_bytes=14737408 allreduce_in_bytes=77504512 allreduce_sums=3280 said_no=80 "
            "pieces_whole=3296 pieces_again=0 pieces_wrong=0 pieces_taken=60632 pieces_not_taken=4732 "
            "catch_ups=0 promises_fulfilled=14 missing_by_order=268 refused=0 moves=0 held_most=18514272 "
            "held_most_request=12714144 held_now=6136012 prompts_held_most=1 told_older=0 incarnations_learnt=0 "
            "chunks_ahead_most=4 link_idled=1 link_idle_ns=1500000")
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

            (d / "node0.log").write_text(counts(9.0, 0) + "   1.0 node 0: loaded shard 0 (layers 0-1, 0.10 GiB read) "
                                                          "in 2.0 s\n")
            (d / "node1.log").write_text("   1.0 node 1: WRONG partial sum\n" + counts(4.0, 1))
            # the coordinator's lines in the logs of the nodes whose devices held it: node 2's, then node 1's after it
            (d / "node2.log").write_text("   0.5 coordinator 5: request 1: begins on node 2 with 0 tokens, attempt 1\n"
                                         "   1.5 coordinator 5: request 1: shard 1 has no node: assigns node 0\n")
            (d / "node1.log").write_text((d / "node1.log").read_text() +
                                         "   2.5 coordinator 4: request 1: begins on node 1 with 2 tokens, attempt 1\n"
                                         "   3.0 coordinator 4: request 1 is recomputed, attempt 2 from step -1\n")
            (d / "requester0.out").write_text("tokens 1 2 3\nms 1000.0 1500.0 2000.0\n")
            seen = {"took": 3.0, "pending": [[5.0, "kill", 1]], "crashed": [1], "oom": [], "unanswered": [1],
                    "started": [[0, 1], [1, 2]], "memory": None, "noise": [{"tag": "requests", "other_cpu": 0.01,
                                                                           "threads": []}]}
            seen = json.loads(json.dumps(seen))
            ok, lines, counts = report(a, d, [[7, 8, 9, 10]], [[1, 2, 3]], seen)
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("request 1 (4 prompt tokens, p0): same; first token after 1000 ms, then 0.50 s a token", text)
        self.assertIn("recomputations 1, shards assigned 1, coordinators on nodes 2, 1", text)
        self.assertIn("nodes' WRONG lines: 1 (first:    1.0 node 1: WRONG partial sum)", text)
        self.assertIn("nodes that ended by themselves: [1]", text)
        self.assertIn("nodes that did not write their counts when asked at the end (theirs below are older): 1", text)
        self.assertIn("node 1: \n", text + "\n")        # restarted, no shard lines: its line all the same
        self.assertIn("faults that never happened (the requests ended first): kill:1@5", text)
        self.assertIn("padding slept, woken after the work was due: 0.02 s of 1.4 s computing", text)
        self.assertIn("sent, all nodes: 276.9 MB in 101218 datagrams, dropped going out 0\n", text)
        self.assertIn("the links up found idle by what waited for them: 2 times, 3.0 ms in all", text)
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

        held = device_time({0: node(0.2, 0.05), 1: node(0.4, 0.05)}, 50.0, True)
        self.assertIn("0.60% of the 50.0 s of requests", held[0])
        self.assertIn("the most a node 0.80% (node 1); nodes over 1%: 0", held[0])
        self.assertTrue(held[1].startswith("  the device's time: held (padding woken late 0.50%"))
        loops = device_time({0: node(0.2, 0.05), 1: node(1.0, 0.05)}, 50.0, True)
        self.assertIn("NOT held", loops[1])
        self.assertIn("nodes over 1%: 1", loops[0])
        woke = device_time({0: node(0.1, 0.3), 1: node(0.1, 0.0)}, 50.0, True)
        self.assertIn("NOT held (padding woken late 1.50%", woke[1])
        edge = device_time({0: node(0.5, 0.2), 1: node(0.5, 0.0)}, 50.0, True)    # 1.00% of each: still held
        self.assertTrue(edge[1].startswith("  the device's time: held"))
        self.assertEqual(device_time({0: {"prompt_compute_ns": 1e9}}, 50.0, True), [])
        self.assertEqual(device_time({0: node(0.1, 0.0)}, None, True), [])


if __name__ == "__main__":
    unittest.main()
