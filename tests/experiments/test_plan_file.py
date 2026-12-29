"""The plan file a run writes (experiments.run.plan_file).

docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import unittest
from pathlib import Path
from unittest import mock

from experiments.run import options
from experiments.run.device import cpu_lines
from experiments.run.plan_file import nominal_memory, plan_lines


def places(o):
    """made up: every node at one address, with the device's padding"""
    return mock.Mock(pad=cpu_lines(o.device), device=o.device, ip=lambda i: "10.0.0.1")


class Plan(unittest.TestCase):
    ARGS = ["--emulate", "duo256m", "--stages", "14", "--shards-per-stage", "16", "--nodes", "240"]

    def plan(self, args):
        """the plan's lines experiments.run writes for args, on a made-up place of the device's padding"""
        o = options.parse(self.ARGS + args)
        return plan_lines(o, Path("/run"), nominal_memory(o), places=places(o))

    def test_plan(self):
        lines = self.plan([])
        self.assertFalse([x for x in lines if x.startswith("host_gbs")])  # no host number in the device's
        for want in (
            "pad 20.9504 20.9504 0.5",
            "cache_kib 2048",
            "core 23926 10536 3200 0",
            "storage_mbs 20",
            "storage_ms 0.5",
            "storage_gb 32",
            "socket_max 4194304 4194304",
            "link_up_mbit 20",
            "link_down_mbit 100",
            "link_delay_ms 20",
            "link_jitter_ms 2",
            "link_loss 0.001",
        ):
            self.assertIn(want, lines)
        self.assertFalse([x for x in lines if x.startswith("multicast")])
        # the budget's plan and the calibration's (no place) take the device's memory and core as the run's does: the
        # layout's splits and division are reckoned by them (planning/step_time.h, stage.h)
        unplaced = plan_lines(options.parse(self.ARGS), Path("/run"), 200)
        self.assertIn("core 23926 10536 3200 0", unplaced)
        self.assertEqual([x.split()[-1] for x in unplaced if x.startswith("pad ")], ["0.5"])
        # the network's facts are the plan's lines, not settings: its links (its datagrams are the least MTU's,
        # everywhere alike: device/network.h)
        self.assertIn("link_up_mbit 10", self.plan(["--up-mbit", "10"]))
        self.assertFalse([x for x in lines if x.startswith("set link_") or x.startswith("datagram_max")])
        # emulated, tc netem gives the links their rates and delay; on the host they have none: no delay, and the
        # uplink's rate only the protocol's own pace (protocol/node/messages.cpp, Node::send_ready_pieces), as
        # everywhere
        on_host = options.parse(["--stages", "2", "--shards-per-stage", "2"])
        host_lines = plan_lines(on_host, Path("/run"), nominal_memory(on_host))
        self.assertIn("link_delay_ms 0", host_lines)
        self.assertIn("link_up_mbit 20", host_lines)
        self.assertFalse([x for x in host_lines if x.startswith("memory")])

    def test_dilation(self):
        """--dilation D, emulated only, 1 or more: the run's plan says it, with its origin (log_t0); a plan with no
        origin (the budget's) says nothing of it"""
        o = options.parse(self.ARGS + ["--dilation", "2"])
        self.assertIn("dilation 2", plan_lines(o, Path("/run"), 200, places=places(o), log_t0=5))
        self.assertFalse([x for x in plan_lines(o, Path("/run"), 200) if x.startswith("dilation")])
        self.assertFalse([x for x in self.plan([]) if x.startswith("dilation")])
        with self.assertRaises(SystemExit):
            options.parse(self.ARGS + ["--dilation", "0.5"])
        with self.assertRaises(SystemExit):
            options.parse(["--stages", "2", "--shards-per-stage", "2", "--dilation", "2"])


if __name__ == "__main__":
    unittest.main()
