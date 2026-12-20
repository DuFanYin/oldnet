"""experiments.run's emulated CPUs (placement.default_cpus, cli.cpus_of): the CPUs a run takes; the options; and the
device's numbers the plan gives a node (model-info --device, through emulator.device_lines).

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from emulator import device_lines
from emulator.host import host_clock, parse_list
from experiments.run import cli
from experiments.run.placement import default_cpus


def host64():
    """{cpu: (ccd, core)} of a host like this one: 32 cores in 4 CCDs of 8, cpu c and c + 32 on core c"""
    return {c: ((c % 32) // 8, c % 32) for c in range(64)}


def of(cpus):
    return {c: host64()[c] for c in parse_list(cpus)}


class Cpus(unittest.TestCase):
    def test_default_one_thread_a_core(self):
        self.assertEqual(default_cpus(host64())[0], "1-23")              # CCD 0-2 but core 0
        self.assertEqual(default_cpus(of("0-7,32-39"))[0], "1-7")        # the container of CCD 0
        self.assertEqual(default_cpus(of("8-15,40-47"))[0], "9-15")      # its first core left
        for cpus in ("0-63", "0-7,32-39"):
            got = parse_list(default_cpus(of(cpus))[0])
            self.assertEqual(len({host64()[c] for c in got}), len(got), "two threads of a core")


class Options(unittest.TestCase):
    ARGS = ["--emulate", "duo256m", "--stages", "14", "--P", "16", "--nodes", "240"]

    def test_past_padding_options(self):
        """--pad-sleep (the padding slept, now the only one) is taken and does nothing; --pad-spin (retired) only
        in a past run's command line (--report)"""
        self.assertTrue(cli.options(self.ARGS, checking=False).slept)
        self.assertTrue(cli.options(self.ARGS + ["--pad-sleep"], checking=False).slept)
        cli.options(self.ARGS + ["--pad-spin"], checking=False)
        with self.assertRaises(SystemExit) as e:
            cli.options(self.ARGS + ["--pad-spin"])
        self.assertIn("retired", str(e.exception))

    def cpus(self, args):
        a = cli.options(self.ARGS + args, checking=False)
        with (mock.patch("emulator.host.limits", return_value=("0-7,32-39", None)),
              mock.patch("emulator.host.ccd_and_core_of", side_effect=lambda cs: {c: host64()[c] for c in cs})):
            cli.cpus_of(a)
        return a

    def test_default(self):
        a = self.cpus([])
        self.assertEqual(a.cpus, "1-7")
        self.assertIn("default", a.cpus_why)

    def test_both_threads_given(self):
        """both threads of a core, given: taken (the device's time is not the host's CPU)"""
        a = self.cpus(["--cpus", "1-3,33"])
        self.assertEqual((a.cpus, a.cpus_why), ("1-3,33", "given"))

    def test_given(self):
        a = self.cpus(["--cpus", "2-5"])
        self.assertEqual((a.cpus, a.cpus_why), ("2-5", "given"))

    def test_storage(self):
        """the emulated device's storage unless given; none on this host unless given"""
        a = cli.options(self.ARGS, checking=False)
        self.assertEqual((a.storage_mbs, a.storage_ms), (20, 0.5))
        a = cli.options(self.ARGS + ["--storage-mbs", "200", "--storage-ms", "0"], checking=False)
        self.assertEqual((a.storage_mbs, a.storage_ms), (200, 0))
        a = cli.options(["--stages", "2", "--P", "2"], checking=False)
        self.assertEqual((a.storage_mbs, a.storage_ms), (0, 0))
        a = cli.options(["--stages", "2", "--P", "2", "--storage-mbs", "200"], checking=False)
        self.assertEqual((a.storage_mbs, a.storage_ms), (200, 0))

    def test_faults(self):
        self.assertEqual(cli.faults(["kill:0-1,5@2", "stop:3@1-4"], 8),
                         [(1.0, "stop", 3), (2.0, "kill", 0), (2.0, "kill", 1), (2.0, "kill", 5), (4.0, "cont", 3)])
        for bad in ("kill:@2", "kill:x@2", "nap:1@2", "kill:9@1"):
            with self.assertRaises(SystemExit):
                cli.faults([bad], 8)


class DeviceSpec(unittest.TestCase):
    """the device's numbers a node is charged by come from device/spec.h (model-info --device) through the plan's
    lines"""

    def test_lines(self):
        """a device's lines by their first word, at the host's clock given; a device of no such name refused, naming
        those there are (the lines themselves: tests/runtime/run_plan_test.cpp, device_lines)"""
        d = device_lines("duo256m")
        self.assertEqual(d["pad"], "pad 20.9504 20.9504 0.5")
        self.assertEqual(d["core"], "core 23926 10536 3200 10100")
        self.assertEqual(device_lines("duo256m", 4.5)["pad"], "pad 17 17 0.5")
        self.assertNotIn("core", device_lines("duo256m", core=False))
        self.assertNotIn("pad", device_lines("host"))
        with self.assertRaisesRegex(ValueError, "one of duo256m, host"):
            device_lines("pi5")

    def test_host_clock(self):
        """a run takes the clock its cores are locked at; any core unlocked, or two locked apart: none (model-info
        takes the one its core costs were measured at)"""
        def sys_with(freqs):
            d = Path(tempfile.mkdtemp())
            for c, (lo, hi) in freqs.items():
                f = d / f"devices/system/cpu/cpu{c}/cpufreq"
                f.mkdir(parents=True)
                (f / "scaling_min_freq").write_text(f"{lo}\n")
                (f / "scaling_max_freq").write_text(f"{hi}\n")
            return d
        locked = sys_with({0: (4500000, 4500000), 32: (4500000, 4500000)})
        self.assertEqual(host_clock([0, 32], locked), (4.5, True))
        loose = sys_with({0: (4500000, 4500000), 32: (1223141, 5487604)})
        self.assertEqual(host_clock([0, 32], loose), (None, False))
        apart = sys_with({0: (4500000, 4500000), 32: (4000000, 4000000)})
        self.assertEqual(host_clock([0, 32], apart), (None, False))
        self.assertEqual(host_clock([0], Path(tempfile.mkdtemp())), (None, False))

    def plan(self, args):
        """the plan's lines experiments.run writes for args, on a made-up place of the device's padding"""
        a = cli.options(self.ARGS + args, checking=False)
        place = mock.Mock(pad=cli.cpu_lines(a.device), ip=lambda i: "10.0.0.1")
        with tempfile.TemporaryDirectory() as d:
            return (Path(d) / cli.write_plan(a, Path(d), place, 0).name).read_text().splitlines()

    ARGS = Options.ARGS

    def test_plan(self):
        lines = self.plan([])
        self.assertFalse([x for x in lines if x.startswith("host_gbs")])   # no host number in the device's
        for want in ("pad 20.9504 20.9504 0.5", "cache_kib 2048", "core 23926 10536 3200 10100", "storage_mbs 20",
                     "storage_ms 0.5", "socket_max 16777216 16777216", "link_up_mbit 20", "link_down_mbit 100",
                     "link_delay_ms 20", "link_jitter_ms 2", "link_loss 0.001"):
            self.assertIn(want, lines)
        self.assertFalse([x for x in lines if x.startswith("multicast")])
        # the budget's plan and the calibration's (no place) take the device's memory and core as the run's does: the
        # layout's splits and division are reckoned by them (model/costs/splits.h)
        with tempfile.TemporaryDirectory() as d:
            unplaced = cli.plan_lines(cli.options(self.ARGS, checking=False), Path(d))
        self.assertIn("core 23926 10536 3200 10100", unplaced)
        self.assertEqual([x.split()[-1] for x in unplaced if x.startswith("pad ")], ["0.5"])
        # the network's facts are the plan's lines, not settings: its links, its datagram
        self.assertIn("datagram_max 2100", self.plan(["--datagram-max", "2100"]))
        self.assertIn("link_up_mbit 10", self.plan(["--up-mbit", "10"]))
        self.assertFalse([x for x in lines if x.startswith("set link_") or x.startswith("set datagram_max")])
        # emulated, tc netem gives the links their rates and delay; on the host they have none, and the runtime paces
        # them, no delay
        self.assertIn("pace_link 0", lines)
        on_host = cli.options(["--stages", "2", "--P", "2"], checking=False)
        with tempfile.TemporaryDirectory() as d:
            host_lines = cli.plan_lines(on_host, Path(d))
            self.assertIn("pace_link 1", host_lines)
            self.assertIn("link_delay_ms 0", host_lines)
            self.assertIn("link_up_mbit 20", host_lines)

    def test_dilation(self):
        """--dilation D, emulated only, 1 or more: the run's plan says it, with its origin (log_t0); a plan with no
        origin (the budget's) says nothing of it"""
        a = cli.options(self.ARGS + ["--dilation", "2"], checking=False)
        place = mock.Mock(pad=cli.cpu_lines(a.device), ip=lambda i: "10.0.0.1")
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("dilation 2", cli.plan_lines(a, Path(d), place, 5))
            self.assertFalse([x for x in cli.plan_lines(a, Path(d), place, 0) if x.startswith("dilation")])
        self.assertFalse([x for x in self.plan([]) if x.startswith("dilation")])
        with self.assertRaises(SystemExit):
            cli.options(self.ARGS + ["--dilation", "0.5"], checking=False)
        with self.assertRaises(SystemExit):
            cli.options(["--stages", "2", "--P", "2", "--dilation", "2"], checking=False)

    def test_no_bandwidth_groups(self):
        """the emulator caps no padded node's memory (the padding charges the device's): experiments.run brings it
        up with no resctrl group and a burner on each thread (resctrl must_stay for nodes not padded, the baseline)"""
        from emulator import config
        from experiments.run import procs
        a = cli.options(self.ARGS, checking=False)
        a.cpus = "1-23"
        seen = []

        def build(cfg, limits, cpu_info, link):
            seen.append(cfg)
            raise config.ConfigError("enough")

        with mock.patch("emulator.config.build", side_effect=build), self.assertRaises(SystemExit):
            with procs.place_of(a, None, None, []):
                pass
        self.assertEqual(seen[0]["emulation"], {"dilation": 1, "rdt": False, "burn": True})

if __name__ == "__main__":
    unittest.main()
