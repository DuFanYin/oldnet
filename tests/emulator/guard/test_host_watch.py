"""emulator.guard.host_watch: what of the host it finds wrong, and the file that says so.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from common import main_checkout
from emulator.guard import host_watch, watchdog
from emulator.guard.trouble import read_mark


class HostWatch(unittest.TestCase):
    def test_nothing_wrong(self):
        """a slow answer or probe is none yet, nor are two stuck"""
        self.assertEqual(host_watch.find_wrong([], 39.0, 9.9, ["a", "b"]), [])

    def test_wrong(self):
        for args, said in ((([], 41.0, 1.0, []), "docker has not answered for 41 s"),
                           (([], 1.0, 12.0, []), "4 KiB written to the root disk have not come back for 12 s"),
                           (([], 1.0, 1.0, ["jbd2", "runc", "runc"]),
                            "3 processes in D state for 25 s on end (jbd2, runc)"),
                           ((["db: Up 1 day (unhealthy)"], 1.0, 1.0, []), "db: Up 1 day (unhealthy)")):
            self.assertEqual(host_watch.find_wrong(*args), [said])

    def test_stuck(self):
        """a crowd that turns over is not stuck, however many there are at each look; the same processes are; a pid
        given to another process is another"""
        n = host_watch.STUCK_LOOKS
        crowd = [{(100 * look + k, "1"): "ip" for k in range(40)} for look in range(n)]
        self.assertEqual(host_watch.find_stuck(crowd), [])
        same = [{**look, (7, "5"): "runc", (8, "5"): "dockerd"} for look in crowd]
        self.assertEqual(host_watch.find_stuck(same), ["dockerd", "runc"])
        self.assertEqual(host_watch.find_stuck(same[1:]), [])
        same[2][7, "6"] = same[2].pop((7, "5"))
        self.assertEqual(host_watch.find_stuck(same), ["dockerd"])

    def test_docker(self):
        out = "a\tUp 3 days (healthy)\nb\tUp 1 hour (unhealthy)\nc\tRestarting (1) 5 seconds ago\nd\tExited (0)\n"
        with mock.patch.object(subprocess, "run") as run:
            run.return_value = subprocess.CompletedProcess([], 0, out, "")
            self.assertEqual(host_watch.look_at_docker(),
                             ["b: Up 1 hour (unhealthy)", "c: Restarting (1) 5 seconds ago"])
            run.return_value = subprocess.CompletedProcess([], 1, "", "Cannot connect to\nthe Docker daemon")
            self.assertEqual(host_watch.look_at_docker(), ["docker ps failed: Cannot connect to the Docker daemon"])
            run.side_effect = subprocess.TimeoutExpired("docker", 30)
            self.assertIsNone(host_watch.look_at_docker())

    def test_d_state(self):
        """a name with a bracket and a space in it; when it started tells two of one pid apart"""
        stat = "41 (a) D b) D 1 " + " ".join(map(str, range(5, 23))) + "\n"
        other = "42 (sh) S 1 " + " ".join(map(str, range(5, 23))) + "\n"
        with (mock.patch.object(host_watch.glob, "glob", return_value=["41", "42"]),
              mock.patch("builtins.open", side_effect=[mock.mock_open(read_data=x)() for x in (stat, other)])):
            self.assertEqual(host_watch.in_d_state(), {(41, "22"): "a) D b"})

    def test_mark(self):
        """whole, read back by the guard, which looks for it where it is written"""
        self.assertEqual(host_watch.MARK, watchdog.MARK)
        self.assertEqual(host_watch.main_checkout(watchdog.ROOT), main_checkout())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "host-watch"
            host_watch.write_mark(["a: Restarting", "docker\nps failed"], path)
            mark = read_mark(path.read_text())
            self.assertEqual(mark.wrong, "a: Restarting; docker ps failed")
            self.assertLess(abs(mark.looked_at - time.time()), 5)
            host_watch.write_mark([], path)
            self.assertEqual(read_mark(path.read_text()).wrong, "")
            self.assertEqual([p.name for p in Path(d).iterdir()], ["host-watch"])


if __name__ == "__main__":
    unittest.main()
