"""The device's numbers a run's nodes are charged by (experiments.run.device): at the clock its costs were measured at,
with a message's work as the layout's profile has it.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import unittest

from common import ROOT
from common.device import device_lines
from experiments.run import options
from experiments.run.calibration import core_ghz_of
from experiments.run.device import device_of

ARGS = ["--emulate", "duo256m", "--stages", "14", "--shards-per-stage", "16", "--nodes", "240"]


class DeviceSpec(unittest.TestCase):
    """the device's numbers a node is charged by come from device/spec.h (device-info --device) through the plan's
    lines"""

    def test_lines(self):
        """a device's lines by their first word, at the host's clock given; a device of no such name refused, naming
        those there are (the lines themselves: tests/runtime/run_plan_test.cpp, device_lines)"""
        d = device_lines("duo256m")
        self.assertEqual(d["pad"], "pad 20.9504 20.9504 0.5")
        self.assertEqual(d["core"], "core 23926 10536 3200 0")
        self.assertEqual(device_lines("duo256m", 4.5)["pad"], "pad 17 17 0.5")
        self.assertNotIn("core", device_lines("duo256m", core=False))
        self.assertNotIn("pad", device_lines("host"))
        with self.assertRaisesRegex(ValueError, "one of duo256m, host"):
            device_lines("pi5")

    def test_clock(self):
        """the costs are the host's ns at the clock calibrate says it measured them at, its last line and no plan's:
        the device's CPU is taken at that clock, its core's costs at the one they were measured at"""
        ghz, table = core_ghz_of("products 8 8\nproduct 1\nops 8\nop 2\nclock 4.5000\n")
        self.assertEqual((ghz, table), (4.5, ["products 8 8", "product 1", "ops 8", "op 2"]))
        with self.assertRaises(ValueError):
            core_ghz_of("products 8 8\nop 2\n")
        slower, faster = device_of("duo256m", 7000), device_of("duo256m", 7000, host_ghz=ghz)
        self.assertEqual((slower["pad"], faster["pad"]), ("pad 20.9504 20.9504 0.5", "pad 17 17 0.5"))
        self.assertEqual((slower["core"], faster["core"]), ("core 23926 10536 3200 7000",) * 2)

    def test_message(self):
        """a message's work is reckoned as the layout's profile has it, what a simulation of the layout charges; a
        layout with no profile, or a device whose core is not charged: none"""
        profile = (ROOT / "simulator/profiles/qwen4-20x16.txt").read_text()
        n = next(line.split()[1] for line in profile.splitlines() if line.startswith("work_message "))
        layout = ["--emulate", "duo256m", "--stages", "20", "--shards-per-stage", "16", "--replication", "2"]
        self.assertEqual(options.parse(layout).device["core"], f"core 23926 10536 3200 {n}")
        self.assertEqual(options.parse(ARGS).device["core"], "core 23926 10536 3200 0")
        self.assertNotIn("core", options.parse([*layout, "--no-core"]).device)


if __name__ == "__main__":
    unittest.main()
