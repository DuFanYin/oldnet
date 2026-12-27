"""common.record: the run directories.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import tempfile
import time
import unittest
from pathlib import Path

from common.record import new_run_dir, runs_dir


class Dirs(unittest.TestCase):
    def test_runs_dir_and_new_run_dir(self):
        with tempfile.TemporaryDirectory() as d:
            p = runs_dir(Path(d) / "a" / "b")
            self.assertTrue(p.is_dir())
            self.assertEqual(runs_dir(p), p)
            first = new_run_dir(p, "x-%H%M%S")
            t0 = time.time()
            second = new_run_dir(p, "x-%H%M%S")         # the same second: the next one's name
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_dir() and second.is_dir())
            self.assertLess(time.time() - t0, 2.5)


if __name__ == "__main__":
    unittest.main()
