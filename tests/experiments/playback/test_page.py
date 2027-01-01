"""The page's fold of a timeline, tested where it runs: in JavaScript, with node (page_test.js, beside this file). And
the whole way from a run to the page: a simulated run writes its events, experiments.playback.timeline puts them
together, the page folds them to what the run says of its own end and plays them to the end.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import io
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments import BUILD, ROOT, playback, record
from experiments.playback import PAGE, pack, timeline
from experiments.record import verdict

# nodes destroyed, one restarted, one stopped for a while, a cut: every kind of thing done to a run
RUN = (
    "--stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 4 --n-gen 12 --fault kill:4@10 "
    "--fault kill:13@10 --fault restart:5@3-8 --fault stop:7@6-9 --fault cut:0-2@4-6"
)


class Page(unittest.TestCase):
    def test_the_fold_and_the_page_over_a_simulated_run(self):
        with tempfile.TemporaryDirectory() as d:
            events, made = Path(d) / "run.events", Path(d) / "run.timeline"
            sim = subprocess.run([BUILD / "simulate", *RUN.split(), "--events", events], capture_output=True, text=True)
            self.assertEqual(sim.returncode, 0, sim.stdout[-2000:] + sim.stderr[-2000:])
            read = record.read(events)
            self.assertTrue(verdict.passed(read), verdict.verdict(read))
            run, of_run = timeline.timeline_of(read.lines)
            self.assertEqual(len(run["recoveries"]), 1)  # of the shard whose two nodes are killed
            self.assertEqual(run["scene"], {"name": "faults", "faults": ["restart", "stop", "cut"]})
            self.assertEqual(len(run["stalls"]), 1)
            for kind in (
                "off",
                "on",
                "stop",
                "cont",
                "cut",
                "heal",
                "start",
                "step_started",
                "allreduce_started",
                "step_done",
                "storage",
                "token",
            ):
                self.assertIn(kind, {e["e"] for e in of_run})
            with open(made, "w") as out:
                playback.write(run, of_run, out)
            page = subprocess.run(
                ["node", ROOT / "tests" / "experiments" / "playback" / "page_test.js", made],
                capture_output=True,
                text=True,
            )
        self.assertEqual(page.returncode, 0, page.stdout + page.stderr)
        self.assertRegex(page.stdout, r"page-tests: \d+ tests, 0 failed")

    def test_the_page_as_one_file_has_every_script_and_fetches_nothing(self):
        out = io.StringIO()
        playback.write(
            {"source": "simulator", "stages": 1, "shards_per_stage": 1, "nodes": 1}, [{"t": 0.5, "e": "end"}], out
        )
        html = pack.packed(out.getvalue())
        self.assertNotRegex(html, r"<(script|link)[^>]*\b(src|href)=")
        self.assertIn('<script id="packed" type="text/plain">\n{"timeline":2,', html)
        scripts = sorted(PAGE.glob("*.js"))
        self.assertGreater(len(scripts), 5)
        for script in scripts:  # each is in the file, and index.html names each
            self.assertIn(script.read_text().splitlines()[1], html, script.name)
        self.assertLess(html.index('id="packed"'), html.index(scripts[0].read_text().splitlines()[1]))
        with self.assertRaisesRegex(ValueError, "empty timeline"):
            pack.packed("")


if __name__ == "__main__":
    unittest.main()
