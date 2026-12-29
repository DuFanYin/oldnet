"""emulator.kernel: what a bring-up and its end do at once does not grow with the nodes; the names in memory.

docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from emulator.host.facts import Mount
from emulator.kernel import AT_ONCE, cgroup, launch, netns, side_by_side


class Few(unittest.TestCase):
    def test_side_by_side(self):
        now, most, lock = [0], [0], threading.Lock()

        def one(x):
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            time.sleep(0.002)
            with lock:
                now[0] -= 1
            return 2 * x

        self.assertEqual(side_by_side(one, range(40)), [2 * x for x in range(40)])
        self.assertEqual(most[0], AT_ONCE)
        self.assertEqual(side_by_side(one, []), [])

    def test_entries(self):
        """the next program starts once one of those before it is no longer launch, or is gone"""
        entries, inside = launch.Entries(), []
        with mock.patch.object(launch.Entries, "is_entering", staticmethod(lambda p: p not in inside)):
            first = [entries.start(object) for _ in range(AT_ONCE)]
            later = threading.Thread(target=lambda: entries.start(lambda: inside.append("started") or object()))
            later.start()
            time.sleep(0.05)
            self.assertEqual(inside, [])
            inside.append(first[2])
            later.join(5)
            self.assertIn("started", inside)
            with mock.patch.object(launch.Entries, "WITHIN_S", 0.05), self.assertRaises(RuntimeError):
                entries.start(object)

    def test_is_entering(self):
        with subprocess.Popen(["sleep", "5"]) as p:
            self.assertFalse(launch.Entries.is_entering(p))
            with mock.patch.object(launch, "LAUNCH", Path("build/sleep")):
                self.assertTrue(launch.Entries.is_entering(p))
                p.kill()
                p.wait()
                self.assertFalse(launch.Entries.is_entering(p))


class Destroyed(unittest.TestCase):
    """cgroup.destroy() on made-up cgroups: a process dies as its cgroup is killed, but in those that are stuck"""

    def destroy(self, count, stuck):
        self.killed, waits = [], []

        def write(path, value):
            self.killed.append(path.parent.name)
            if path.parent.name not in stuck:
                (path.parent / "cgroup.procs").write_text("")

        def wait_empty(dirs, seconds):
            waits.append(len(list(dirs)))
            return not any(cgroup.there(d) for d in dirs)

        with tempfile.TemporaryDirectory() as tmp:
            nodes = Path(tmp)
            for i in range(count):
                (nodes / f"n{i}").mkdir()
                (nodes / f"n{i}" / "cgroup.procs").write_text("5\n")
            with (
                mock.patch.object(cgroup, "NODES", nodes),
                mock.patch.object(cgroup, "_w", write),
                mock.patch.object(cgroup, "wait_empty", wait_empty),
                mock.patch.object(Path, "rmdir", lambda d: None),
            ):
                gone, left = cgroup.destroy()
        return gone, len(left), waits

    def test_a_few_at_a_time(self):
        self.assertEqual(self.destroy(10, ()), (10, 0, [4, 4, 2, 10]))

    def test_stuck(self):
        """once one does not die, the rest is killed with no wait between"""
        self.assertEqual(self.destroy(40, {f"n{i}" for i in range(40)})[2], [4, 40])
        self.assertEqual(len(self.killed), 40)


class Names(unittest.TestCase):
    def held(self, *types):
        with (
            mock.patch.object(netns, "mounts", lambda: [Mount("x", "/run/netns", t) for t in types]),
            mock.patch.object(subprocess, "run") as run,
            mock.patch.object(Path, "mkdir"),
        ):
            netns.hold_names()
            return run.call_count

    def test_names(self):
        """a memory file system is mounted unless one is what is seen there"""
        self.assertEqual(
            [self.held(), self.held("overlay"), self.held("overlay", "tmpfs"), self.held("tmpfs", "nsfs")], [1, 1, 0, 1]
        )


if __name__ == "__main__":
    unittest.main()
