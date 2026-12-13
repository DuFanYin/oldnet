"""experiments.run's report from a run directory's files: on made-up files with a seen.json, and --report on
runs of runs/runtime/ against the summary.txt they wrote, word for word.

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from experiments.run import RUNS, cli
from experiments.run.report import report

RUNS_TRIED = ("1213-135340-c30",)
# a node's counts lines: two as a node wrote them, the steps' made up
NET = ("   {t} node {i}: counts net in_tcp=2 in_udp=28825 in_mc=41119 in_bytes=82097080 out_tcp=0 "
       "out_udp=50609 out_mc=60520 out_bytes=138457881 lost=0 connections_out=0 connections_in=0")
PROTOCOL = ("   {t} node {i}: counts protocol pushed=3418 pushed_bytes=75466008 pushed_rule_l=9 "
            "pushed_rule_l_bytes=753828 pushed_away=0 pushed_away_bytes=0 rule_l_times=2 pushed_rule_l_all=0 "
            "answered=805 answered_bytes=16277748 checkpoints_pushed=0 checkpoints_pushed_bytes=0 "
            "checkpoints_answered=0 checkpoints_answered_bytes=0 states_given=2 states_given_bytes=39569132 "
            "pulls=374 pulls_at_once=9 pulled_partials=354 pulled_inputs=0 pulled_tokens=20 asked=93 "
            "asked_say=43 pulled_pieces=281 repaired=0 repaired_bytes=0 bulk_asks=0 "
            "partials_whole_bytes=14737408 allreduce_in_bytes=77504512 allreduce_sums=3280 said_no=80 "
            "pieces_whole=3296 pieces_again=0 pieces_wrong=0 pieces_taken=60632 pieces_not_taken=4732 "
            "caught_behind=0 promises_kept=14 lost_by_order=268 refused=0 moves=0 held_most=18514272 "
            "held_most_request=12714144 held_now=6136012 pre_most=1 told_older=0 incarnations_learnt=0 "
            "chunks_ahead_most=4")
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
            (d / "client0.out").write_text("tokens 1 2 3\nms 1000.0 1500.0 2000.0\nrecomputations 0 assigns 1\n")
            seen = {"took": 3.0, "pending": [[5.0, "kill", 1]], "crashed": [1], "oom": [], "unanswered": [1],
                    "started": [[0, 1], [1, 2]], "memory": None, "noise": [{"tag": "requests", "other_cpu": 0.01,
                                                                           "threads": []}]}
            seen = json.loads(json.dumps(seen))
            ok, lines, counts = report(a, d, [[7, 8, 9, 10]], [[1, 2, 3]], seen)
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("request 1 (4 prompt tokens, p0): same; first token after 1000 ms, then 0.50 s a token", text)
        self.assertIn("nodes' WRONG lines: 1 (first:    1.0 node 1: WRONG partial sum)", text)
        self.assertIn("nodes that ended by themselves: [1]", text)
        self.assertIn("nodes that did not write their counts when asked at the end (theirs below are older): 1", text)
        self.assertIn("node 1: \n", text + "\n")        # restarted, no shard lines: its line all the same
        self.assertIn("faults that never happened (the requests ended first): kill:1@5", text)
        self.assertIn("padding slept, woken after the work was due: 0.02 s of 1.4 s computing", text)
        self.assertIn("sent, all nodes: 276.9 MB (0 tcp, 101218 udp, 121040 multicast), dropped going out 0", text)
        self.assertIn("  == CPU busy outside the node cgroups", text)
        self.assertTrue(lines[-1].startswith("FAIL: ") and lines[-1].endswith("(3.0 s of requests)"))
        self.assertEqual(counts[0]["decode_steps"], 3)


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


if __name__ == "__main__":
    unittest.main()
