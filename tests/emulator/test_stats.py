"""emulator.host (ranges, /proc/stat, keyed and pressure files), emulator.noise's per-thread noise, and the checks'
histograms.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import random
import tempfile
import unittest
from pathlib import Path

from emulator.host import (
    busy,
    busy_between,
    cpu_sum,
    fmt_list,
    parse_keyed,
    parse_list,
    pressure_full_us,
    proc_stat,
    softirqs,
)
from emulator.noise import busy_shares, noise_lines, thread_use


class Ranges(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(parse_list("0-3,7"), [0, 1, 2, 3, 7])
        self.assertEqual(fmt_list([7, 0, 2, 1, 3]), "0-3,7")
        self.assertEqual(fmt_list([]), "")
        self.assertEqual(parse_list(""), [])
        self.assertEqual(parse_list("0-7,32-39\n"), [*range(8), *range(32, 40)])
        for bad in ("a", "1-", "1-2-3"):
            with self.assertRaises(ValueError):
                parse_list(bad)

    def test_round_trip(self):
        rnd = random.Random(1)
        for _ in range(200):
            xs = sorted(rnd.sample(range(600), rnd.randint(1, 60)))
            self.assertEqual(parse_list(fmt_list(xs)), xs)
            text = fmt_list(xs)
            self.assertEqual(fmt_list(parse_list(text)), text)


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


class Noise(unittest.TestCase):
    def test_our_nodes_are_not_others(self):
        # CPU 1 busy 0.9 of 10 s: three nodes of ours on it used 0.6 s, its burner 0.2 s; others 0.1 s
        use = thread_use({1: 9.0, 2: 5.0}, {0: 2.0, 1: 2.0, 2: 2.0, 3: 4.0}, {0: 1, 1: 1, 2: 1, 3: 2},
                         {1: 2.0}, 10.0)
        self.assertEqual(use[1], {"busy": 0.9, "nodes": 0.6, "burn": 0.2, "others": 0.1})
        self.assertEqual(use[2], {"busy": 0.5, "nodes": 0.4, "burn": 0.0, "others": 0.1})

    def test_never_below_zero(self):
        self.assertEqual(thread_use({1: 1.0}, {0: 2.0}, {0: 1}, {}, 10.0)[1]["others"], 0.0)

    def test_lines(self):
        noise = [{"tag": "requests", "other_cpu": 0.02, "threads": [
            {"cpu": 1, "busy": 0.9, "nodes": 0.6, "burn": 0.2, "others": 0.1, "sibling": 33, "sibling_nodes": False,
             "sibling_busy": 0.3},
            {"cpu": 2, "busy": 0.5, "nodes": 0.45, "burn": 0.0, "others": 0.05, "sibling": 34, "sibling_nodes": True,
             "sibling_busy": 0.9}]}]
        lines = noise_lines(noise)
        self.assertIn("mean 2.0%, max 2.0% (requests)", lines[0])
        self.assertIn("per thread of our nodes, others up to 10.0% (CPU 1: busy 90.0%, our nodes 60.0%, burner 20.0%), "
                      "mean 7.5%", lines[1])
        self.assertIn("free of nodes, busy up to 30.0% (CPU 33)", lines[1])
        self.assertEqual(noise_lines([]), [])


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
