"""emulator.guard.trouble: each reason to end a bring-up or not to begin one, and none otherwise.

docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import unittest
from dataclasses import replace

from emulator.guard.trouble import (
    GIB,
    MARK_LIMIT_S,
    PROBE_LIMIT_S,
    HostSide,
    Look,
    find_shortfall,
    find_silence,
    find_trouble,
    read_mark,
)
from emulator.host.this_host import MEMORY_FLOOR, MEMORY_MARGIN

QUIET = Look(
    now=1000.0, probe_age_s=1.2, available=100 * GIB, held=150 * GIB, limit=384 * GIB, host_side=HostSide(996.0, "")
)


class Trouble(unittest.TestCase):
    def test_none(self):
        self.assertIsNone(find_trouble(QUIET))

    def test_each_just_within_and_just_past(self):
        for within, past, said in (
            (dict(probe_age_s=PROBE_LIMIT_S - 0.1), dict(probe_age_s=PROBE_LIMIT_S), "has not come back for 10 s"),
            (
                dict(host_side=HostSide(1000.1 - MARK_LIMIT_S, "")),
                dict(host_side=HostSide(1000.0 - MARK_LIMIT_S, "")),
                "last looked 20 s ago",
            ),
            (
                dict(host_side=HostSide(999.0, "")),
                dict(host_side=HostSide(999.0, "db: Up 2 days (unhealthy)")),
                "the host: db: Up 2 days (unhealthy)",
            ),
            (dict(available=MEMORY_FLOOR), dict(available=MEMORY_FLOOR - 1), "under the 60 GiB"),
            (
                dict(held=384 * GIB - MEMORY_MARGIN),
                dict(held=384 * GIB - MEMORY_MARGIN + 1),
                "within 8 GiB of its limit",
            ),
            (dict(limit=None, held=500 * GIB), dict(host_side=None), "has said nothing"),
        ):
            self.assertIsNone(find_trouble(replace(QUIET, **within)), within)
            self.assertIn(said, find_trouble(replace(QUIET, **past)) or "", past)

    def test_silence(self):
        """the host's side not there is told from what it says"""
        self.assertIsNone(find_silence(replace(QUIET, host_side=HostSide(999.0, "docker has not answered for 41 s"))))
        self.assertIsNotNone(find_silence(replace(QUIET, host_side=None)))

    def test_mark(self):
        self.assertEqual(read_mark("1000.250\n\n"), HostSide(1000.25, ""))
        self.assertEqual(read_mark("1000.250\na: Restarting (1)\n"), HostSide(1000.25, "a: Restarting (1)"))
        self.assertIsNone(read_mark(""))

    def test_shortfall(self):
        """what 1280 nodes hold by their budget leaves the floor where what they are let to hold does not"""
        self.assertIsNone(find_shortfall(100 * GIB, 100 * GIB + MEMORY_FLOOR))
        said = find_shortfall(100 * GIB, 100 * GIB + MEMORY_FLOOR - 1)
        self.assertIn("hold up to 100.0 GiB and the host has 160.0 GiB available: 60.0 GiB would be left", said)


if __name__ == "__main__":
    unittest.main()
