"""emulator.guard.watchdog: how it stands by a bring-up and ends it, with the host's numbers, its owner and what
is up made up.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import contextlib
import io
import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from emulator.guard import watchdog
from emulator.guard.trouble import GIB
from emulator.host import facts


class Guard(unittest.TestCase):
    """main() in a thread of this process, its stdin a pipe that is the owner's end"""

    def setUp(self):
        self.d = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.available, self.done, self.status = 100 * GIB, [], None
        paths = {
            "SHM": self.d / "shm",
            "STATE": self.d,
            "PROBE": self.d / "probe",
            "ACTIVE": self.d / "active.json",
            "MARK": self.d / "host-watch",
        }
        self.active, self.mark_file = paths["ACTIVE"], paths["MARK"]
        for name, path in paths.items():
            self.enterContext(mock.patch.object(watchdog, name, path))
        for module, name, value in (
            (facts, "available_memory", lambda: self.available),
            (facts, "held_memory", lambda: 100 * GIB),
            (facts, "limits", lambda: ("0-7", 384 * GIB)),
            (facts, "in_d_state", lambda: [("ip", "do_lock_mount")]),
            (watchdog, "lock_code", lambda: "none"),
            (watchdog.cgroup, "NODES", self.d / "none"),
            (watchdog.cgroup, "destroy", lambda: self.done.append("nodes killed") or (3, [])),
            (watchdog.storage, "detach", lambda: self.done.append("storages detached") or (3, [])),
            (watchdog, "take_down", lambda groups, burners: self.done.append(("down", groups)) or ({}, [])),
            (os, "kill", self.kill),
            (os, "getppid", lambda: 77),
        ):
            self.enterContext(mock.patch.object(module, name, value))
        self.enterContext(mock.patch.object(sys, "argv", ["watchdog", "oldnet-g0"]))
        self.owner_dies = True
        r, self.owner = os.pipe()
        self.enterContext(mock.patch.object(sys, "stdin", mock.Mock(buffer=self.enterContext(open(r, "rb")))))
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.mark()
        self.thread = None
        self.addCleanup(self.end_thread)  # added last, so it runs first: main() ends before any patch is undone

    def end_thread(self):
        """main() is made to end, by its owner's end and by nothing being up, and waited for. Were it still running
        when the patches are undone, it could reach the real kill and teardown: the process ends first."""
        if self.owner is not None:
            os.close(self.owner)
            self.owner = None
        self.active.unlink(missing_ok=True)
        if self.thread is not None:
            self.thread.join(60)
            if self.thread.is_alive():
                sys.__stderr__.write("test_watchdog: main() did not end; leaving before its patches are undone\n")
                sys.__stderr__.flush()
                os._exit(70)

    def mark(self, wrong="", ago=0.0):
        self.mark_file.write_text(f"{time.time() - ago:.3f}\n{wrong}\n")

    def kill(self, pid, sig):
        self.done.append((pid, sig))
        if self.owner_dies:
            self.leave()

    def leave(self, said=b""):
        os.write(self.owner, said)
        os.close(self.owner)
        self.owner = None

    def start(self):
        self.thread = threading.Thread(target=lambda: setattr(self, "status", watchdog.main()))
        self.thread.start()
        while not self.out.getvalue() and self.thread.is_alive():
            time.sleep(0.01)
        return self.out.getvalue().strip()

    def join(self):
        self.thread.join(20)
        self.assertFalse(self.thread.is_alive())
        return self.status

    def log(self):
        return watchdog.log_of(77).read_text()

    def test_the_owners_end(self):
        """whatever it left is taken down, and the file that says something is up removed; nobody is signalled"""
        self.active.write_text("{}")
        self.assertEqual(self.start(), "ready")
        self.leave()
        self.assertEqual((self.join(), self.done, self.active.exists()), (0, [("down", ["oldnet-g0"])], False))

    def test_trouble(self):
        """the host is freed first, then the owner told, then all that is left taken down; and why is said"""
        self.assertEqual(self.start(), "ready")
        self.available = 10 * GIB
        self.assertEqual(self.join(), 0)
        self.assertEqual(
            self.done, ["nodes killed", "storages detached", (77, signal.SIGTERM), ("down", ["oldnet-g0"])]
        )
        self.assertIn("the host has 10 GiB available", watchdog.why_of(77).read_text())
        self.assertIn("TRIGGER", self.log())
        self.assertIn("in D state: 1 ip at do_lock_mount", self.log())

    def test_the_hosts_side(self):
        """a word of it, and its mark no longer made, end what is up"""
        self.assertEqual(self.start(), "ready")
        self.mark("b: Up 1 hour (unhealthy)")
        self.assertEqual(self.join(), 0)
        self.assertIn("the host: b: Up 1 hour (unhealthy)", watchdog.why_of(77).read_text())

    def test_not_ready(self):
        """nothing begins into trouble, nor with no host's side, which it says how to start"""
        self.mark(ago=60)
        self.assertIn("last looked 60 s ago; it is started on the host by python3 /", self.start())
        self.assertEqual((self.join(), self.done), (1, []))

    def test_handed_over(self):
        """its owner gone, it stays by what is up until that is down, and touches nothing then"""
        self.active.write_text("{}")
        self.assertEqual(self.start(), "ready")
        self.leave(f"{watchdog.HANDED_OVER} {' '.join(map(str, watchdog.identity(self.active)))}\n".encode())
        time.sleep(2.5)
        self.assertTrue(self.thread.is_alive())
        self.active.unlink()
        self.assertEqual((self.join(), self.done), (0, []))

    def test_trouble_once_handed_over(self):
        """nobody to tell: it takes all down itself"""
        self.active.write_text("{}")
        self.assertEqual(self.start(), "ready")
        self.leave(f"{watchdog.HANDED_OVER} {' '.join(map(str, watchdog.identity(self.active)))}\n".encode())
        self.available = 0
        self.assertEqual((self.join(), self.active.exists()), (0, False))
        self.assertEqual(self.done, ["nodes killed", "storages detached", ("down", ["oldnet-g0"])])


class Code(unittest.TestCase):
    def test_locked(self):
        """what is executed fits what a process may lock here"""
        self.assertRegex(watchdog.lock_code(), r"^[1-9]\d+ of its files' \d+ KiB locked in memory$")


if __name__ == "__main__":
    unittest.main()
