"""experiments.run's report from a run directory's files: on made-up files with a seen.json, and --report on
runs of runs/runtime/ against the summary.txt they wrote (those runs have no seen.json: what their files do not
hold is left out, and the memory comes from mem.tsv's rows, rounded to 0.01 MiB).

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

from experiments.run import RUNS, cli
from experiments.run.report import report

RUNS_TRIED = ("1211-072215-sp-r1", "1211-072637-sp-r2", "1211-032746-s5-512-k25")
STEPS = ("   {t} node {i}: steps: decode 3 (computing 0.300 s, at all-reduces 0.150 s, for the CPU 0.000 s); prompt 1 "
         "of 4 tokens (computing 0.400 s, at all-reduces 0.100 s, for the CPU 0.000 s); late 0.010 s")


class MadeUp(unittest.TestCase):
    def test_report(self):
        a = cli.options(["--stages", "1", "--P", "2", "--emulate", "duo256m", "--pad-sleep", "--cpus", "1-2",
                         "--fault", "kill:1@5"], checking=False)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "node0.log").write_text(STEPS.format(t=9.0, i=0) + "\n   1.0 node 0: loaded shard 0 (layers 0-1, "
                                                                    "0.10 GiB read) in 2.0 s\n")
            (d / "node1.log").write_text("   1.0 node 1: WRONG partial sum\n" + STEPS.format(t=4.0, i=1) + "\n")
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
        self.assertIn("  == CPU busy outside the node cgroups", text)
        self.assertTrue(lines[-1].startswith("FAIL: ") and lines[-1].endswith("(3.0 s of requests)"))
        self.assertEqual(counts[0]["decode_steps"], 3)


def number(line):
    return [float(x) for x in re.findall(r"\d+\.\d+", line)]


class Regenerated(unittest.TestCase):
    """--report on runs without seen.json, against their summary.txt"""

    def check(self, name):
        d = RUNS / name
        if not (d / "summary.txt").exists():
            self.skipTest(f"no {d}")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "summary-report.txt"
            with contextlib.redirect_stdout(io.StringIO()):
                rc = cli.report_dir(d, out)
            new = out.read_text().splitlines()
        old = (d / "summary.txt").read_text().splitlines()
        self.assertEqual(rc, 0 if old[-1].startswith("PASS") else 1)
        # what the files do not hold: left out of the new, said so in one line
        gone = ("the cgroup's peak since it was made", "cgroups that reached memory.max", "== CPU busy outside",
                "others on a node's own CPU")
        old_kept = [x for x in old if not any(g in x for g in gone)]
        self.assertTrue(new[-2].startswith("  not in the run's files"))
        new_kept = new[:-2] + new[-1:]
        self.assertEqual(len(old_kept), len(new_kept))
        for o, n in zip(old_kept, new_kept, strict=True):
            if o.startswith("  memory"):        # from mem.tsv's rows: 0.01 MiB, and moves of a quarter MiB
                self.assertEqual(re.sub(r"\d+\.\d+", "#", o), re.sub(r"\d+\.\d+", "#", n))
                for x, y in zip(number(o), number(n), strict=True):
                    self.assertLessEqual(abs(x - y), 0.15, f"{o} / {n}")
            elif o.startswith(("PASS", "FAIL")):   # the requests' time from the clients' logs
                self.assertEqual(o.split(" (")[0], n.split(" (")[0])
                self.assertLessEqual(abs(number(o)[0] - number(n)[0]), 0.5)
            else:
                self.assertEqual(o, n)

    def test_runs(self):
        for name in RUNS_TRIED:
            with self.subTest(run=name):
                self.check(name)


if __name__ == "__main__":
    unittest.main()
