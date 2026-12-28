"""emulator.host.facts: /proc/stat, the softirqs, keyed and pressure files.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import tempfile
import unittest
from pathlib import Path

from emulator.host.facts import (
    busy,
    busy_between,
    busy_shares,
    cpu_sum,
    parse_keyed,
    pressure_full_us,
    proc_stat,
    softirqs,
)


class Kernel(unittest.TestCase):
    STAT = ("cpu  10 0 10 100 0 0 0 0 0 0\n"
            "cpu0 1 2 3 40 5 6 7 8 0 0\n"
            "cpu7 10 0 0 90 0 0 0 0 0 0\n"
            "intr 1 2 3\n")

    def test_proc_stat(self):
        per = proc_stat(self.STAT)
        self.assertEqual(sorted(per), [0, 7])
        self.assertEqual(per[0]["softirq"], 7)
        self.assertEqual(busy(per[0]), 1 + 2 + 3 + 6 + 7 + 8)
        tot = cpu_sum(per, [0, 7])
        self.assertEqual((tot["user"], tot["idle"]), (11, 130))
        self.assertEqual(busy(tot), 37)

    def test_busy_between_two_looks(self):
        """a CPU's ticks busy and in all, of those both looks saw; the share busy, none of a CPU whose clock stood"""
        later = proc_stat("cpu0 11 2 3 60 5 6 7 8 0 0\ncpu7 10 0 0 90 0 0 0 0 0 0\ncpu9 1 0 0 1 0 0 0 0 0 0\n")
        self.assertEqual(busy_between(proc_stat(self.STAT), later), {0: (10, 30), 7: (0, 0)})
        self.assertEqual(busy_shares(proc_stat(self.STAT), later), {0: 10 / 30, 7: 0.0})

    def test_softirqs(self):
        text = "              CPU0       CPU2\n    HI:          1          2\nNET_RX:         30         40\n"
        self.assertEqual(softirqs(text), {"HI": {0: 1, 2: 2}, "NET_RX": {0: 30, 2: 40}})

    def test_keyed(self):
        self.assertEqual(parse_keyed("usage_usec 12\nuser_usec 3\nnr_periods x\n"), {"usage_usec": 12, "user_usec": 3})

    def test_pressure(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "memory.pressure"
            p.write_text("some avg10=0.00 avg60=0.00 avg300=0.00 total=99\n"
                         "full avg10=0.00 avg60=0.00 avg300=0.00 total=1234\n")
            self.assertEqual(pressure_full_us(p), 1234)
            self.assertIsNone(pressure_full_us(Path(d) / "none"))


class EmulatedTime(unittest.TestCase):
    def test_a_histogram_in_emulated_time(self):
        from emulator.validate.common import hist_merge, hist_stats
        from emulator.validate.network import scaled

        h = hist_merge([{"b": [[100, 3], [400, 1]], "over": 0, "max_us": 400.5, "count": 4, "sum_us": 700.0}])
        wall = hist_stats(h)
        self.assertEqual(scaled(wall, 1), {k: (v if k == "count" else round(v, 1)) for k, v in wall.items()})
        self.assertEqual(scaled(wall, 4), {"count": 4, "mean": 43.8, "p50": 25.0, "p90": 100.0, "p99": 100.0,
                                           "p999": 100.0, "max": 100.1})


if __name__ == "__main__":
    unittest.main()
