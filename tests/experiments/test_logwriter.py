"""experiments.run's LogWriter: a process's stdout and stderr through a pipe into its log file, whole lines, the
lines of a process killed written still, a restart's appended.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path

from experiments.run.procs import LogWriter

# a line on stderr, one on stdout, as many as asked; a file made once they are written (argv[4], if given); then
# it waits to be killed, or ends
LOGGER = ("import os, sys, time\n"
          "n, wait = int(sys.argv[1]), sys.argv[2] == 'wait'\n"
          "for k in range(n):\n"
          "    os.write(2 if k % 2 else 1, f'{sys.argv[3]} line {k}\\n'.encode())\n"
          "os.write(1, b'logged\\n')\n"
          "if len(sys.argv) > 4:\n"
          "    open(sys.argv[4], 'w').close()\n"
          "time.sleep(60 if wait else 0)\n")


class Logs(unittest.TestCase):
    def test_lines_kept_and_killed_written(self):
        with tempfile.TemporaryDirectory() as d:
            logs = LogWriter()
            a, b = Path(d) / "a.log", Path(d) / "b.log"
            pa = logs.popen([sys.executable, "-c", LOGGER, "2000", "end", "a"], a, "w")
            done = Path(d) / "b.done"
            pb = logs.popen([sys.executable, "-c", LOGGER, "500", "wait", "b", done], b, "a")
            pa.wait()
            t0 = time.monotonic()
            while not done.exists():    # killed once it has logged, whether its lines are in the file yet or not
                self.assertLess(time.monotonic() - t0, 10)
                time.sleep(0.001)
            pb.send_signal(signal.SIGKILL)
            pb.wait()
            pc = logs.popen([sys.executable, "-c", LOGGER, "3", "end", "c"], b, "a")    # a restart: appended
            pc.wait()
            logs.drain()
            got_a = a.read_text().splitlines()
            self.assertEqual(got_a, [*(f"a line {k}" for k in range(2000)), "logged"])
            got_b = b.read_text().splitlines()
            self.assertEqual(got_b, [*(f"b line {k}" for k in range(500)), "logged",
                                     *(f"c line {k}" for k in range(3)), "logged"])

    def test_drain_waits_for_the_end(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "d.log"
            logs = LogWriter()
            q = logs.popen([sys.executable, "-c", "import os, time; time.sleep(0.3); os.write(2, b'late\\n')"], p, "w")
            logs.drain()    # the process not waited for: drain waits for its pipe's end
            self.assertEqual(p.read_text(), "late\n")
            q.wait()        # then reaped

    def test_truncated(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.log"
            p.write_text("before\n")
            logs = LogWriter()
            logs.popen([sys.executable, "-c", LOGGER, "1", "end", "c"], p, "w").wait()
            logs.drain()
            self.assertEqual(p.read_text(), "c line 0\nlogged\n")


if __name__ == "__main__":
    unittest.main()
