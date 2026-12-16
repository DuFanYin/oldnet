"""experiments.run's emulated CPUs (placement.default_cpus, placement.refusal): the CPUs a run takes, what it
refuses; the options; and the device's numbers the plan gives a node (src/emulator/devices.py).

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from emulator.devices import DEVICES, HOST_CORE_US, padding_lines
from emulator.stats import parse_list
from experiments.run import cli
from experiments.run.placement import default_cpus, refusal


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
            self.assertIsNone(refusal(got, of(cpus)))

    def test_refuses_both_threads(self):
        self.assertIn("both threads", refusal(parse_list("1-7,33"), of("1-7,33")))
        self.assertIn("both threads", refusal(parse_list("0-23,32-38"), of("0-23,32-38")))
        self.assertIsNone(refusal(parse_list("1-7"), of("1-7")))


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
        with (mock.patch("emulator.cgroup.limits", return_value=("0-7,32-39", None)),
              mock.patch("emulator.cpus.topology", side_effect=lambda cs: {c: host64()[c] for c in cs})):
            cli.cpus_of(a)
        return a

    def test_default(self):
        a = self.cpus([])
        self.assertEqual(a.cpus, "1-7")
        self.assertIn("default", a.cpus_why)

    def test_refuses_siblings(self):
        with self.assertRaises(SystemExit) as e:
            self.cpus(["--cpus", "1-3,33"])
        self.assertIn("both threads", str(e.exception))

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


class Device(unittest.TestCase):
    """the device's numbers a node is charged by come from src/emulator/devices.py through the plan's lines"""

    def test_lines(self):
        self.assertEqual(padding_lines("duo256m", 1),
                         ["pad 21.4 21.4 0.4", "cache_kib 512", "core 60256 26432 6720000"])
        self.assertEqual(padding_lines("duo256m", 1, core=False), ["pad 21.4 21.4 0.4", "cache_kib 512"])
        self.assertEqual(padding_lines("host", 1), [])

    def test_simulator_core(self):
        """the simulator's device core (simulator/world_environment.h, WorldConfig) is the duo256m's: HOST_CORE_US
        times its single-threaded factor, us"""
        text = (Path(__file__).resolve().parent.parent / "simulator" / "world_environment.h").read_text()
        got = re.search(r"double core_in_us = ([\d.]+), core_out_us = ([\d.]+), core_per_s_us = ([\d.]+);", text)
        self.assertIsNotNone(got)
        h, f = HOST_CORE_US, DEVICES["duo256m"].cpu[1]
        want = ((h["p_in"] + h["k_in"]) * f, (h["p_out"] + h["k_out"]) * f, h["per_s"] * f)
        for g, w in zip(got.groups(), want, strict=True):
            self.assertAlmostEqual(float(g), w, places=6)

    def plan(self, args):
        """the plan's lines experiments.run writes for args, on a made-up place of the device's padding"""
        a = cli.options(self.ARGS + args, checking=False)
        place = mock.Mock(multicast="1 0", pad=padding_lines(a.emulate, 1), ip=lambda i: "10.0.0.1",
                          domain=lambda i: None)
        with tempfile.TemporaryDirectory() as d:
            return (Path(d) / cli.write_plan(a, Path(d), place, 0).name).read_text().splitlines()

    ARGS = Options.ARGS

    def test_plan(self):
        lines = self.plan([])
        self.assertFalse([x for x in lines if x.startswith("host_gbs")])   # no host number in the device's
        for want in ("pad 21.4 21.4 0.4", "cache_kib 512", "core 60256 26432 6720000", "storage_mbs 20",
                     "storage_ms 0.5", "socket_max 4194304 4194304", "link_mbit 100", "datagram_max 1200"):
            self.assertIn(want, lines)
        # the network's facts are the plan's lines, not settings: the device's port, the network's datagram
        self.assertIn("datagram_max 2100", self.plan(["--datagram-max", "2100"]))
        self.assertIn("link_mbit 1000", self.plan(["--emulate", "host"]))
        self.assertFalse([x for x in lines if x.startswith("set link_mbit") or x.startswith("set datagram_max")])
        # emulated, tc netem gives the links their rate; on the host the loopback has none, and the runtime paces them
        self.assertIn("pace_link 0", lines)
        on_host = cli.options(["--stages", "2", "--P", "2"], checking=False)
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("pace_link 1", cli.plan_lines(on_host, Path(d)))

    def test_no_bandwidth_groups(self):
        """the emulator caps no padded node's memory (the padding charges the device's): experiments.run brings it
        up with no resctrl group and a burner on each thread (resctrl stays for nodes not padded, the baseline)"""
        from emulator import lifecycle
        from experiments.run import procs
        a = cli.options(self.ARGS, checking=False)
        a.cpus = "1-23"
        seen = []

        def topo_of(cfg):
            seen.append(cfg)
            raise lifecycle.RefusedError("enough")

        with mock.patch("emulator.lifecycle.topo_of", side_effect=topo_of), self.assertRaises(SystemExit):
            with procs.place_of(a, None, None):
                pass
        self.assertEqual(seen[0]["emulation"], {"dilation": 1, "rdt": False, "burn": True})

if __name__ == "__main__":
    unittest.main()
