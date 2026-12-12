"""experiments.run's padding modes (placement.Padding): the CPUs they take, what they refuse, what follows from
them; the options that choose one; and the device's numbers the plan gives a node (emulator/devices.py).

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from emulator import topo
from emulator.devices import DEVICES, padding_lines
from emulator.stats import parse_list
from experiments.run import cli
from experiments.run.placement import DUO_CPUS, EXTRA_ROWS, Padding


def host64():
    """{cpu: (ccd, core)} of a host like this one: 32 cores in 4 CCDs of 8, cpu c and c + 32 on core c"""
    return {c: ((c % 32) // 8, c % 32) for c in range(64)}


def of(cpus):
    return {c: host64()[c] for c in parse_list(cpus)}


class Modes(unittest.TestCase):
    def test_spun(self):
        p = Padding(False)
        self.assertEqual(p.default_cpus(host64())[0], DUO_CPUS)
        self.assertIsNone(p.refusal(parse_list(DUO_CPUS), of(DUO_CPUS)))
        self.assertTrue(p.rdt("duo256m"))
        self.assertFalse(p.rdt("host"))
        self.assertFalse(p.burn)
        self.assertEqual(p.extra_rows, EXTRA_ROWS)

    def test_slept(self):
        p = Padding(True)
        self.assertFalse(p.rdt("duo256m"))
        self.assertTrue(p.burn)
        self.assertEqual(p.extra_rows, 0)

    def test_slept_default_one_thread_a_core(self):
        p = Padding(True)
        self.assertEqual(p.default_cpus(host64())[0], "1-23")              # CCD 0-2 but core 0
        self.assertEqual(p.default_cpus(of("0-7,32-39"))[0], "1-7")        # the container of CCD 0
        self.assertEqual(p.default_cpus(of("8-15,40-47"))[0], "9-15")      # its first core left
        for cpus in ("0-63", "0-7,32-39"):
            got = parse_list(p.default_cpus(of(cpus))[0])
            self.assertEqual(len({host64()[c] for c in got}), len(got), "two threads of a core")
            self.assertIsNone(p.refusal(got, of(cpus)))

    def test_slept_refuses_both_threads(self):
        p = Padding(True)
        self.assertIn("both threads", p.refusal(parse_list("1-7,33"), of("1-7,33")))
        self.assertIn("both threads", p.refusal(parse_list(DUO_CPUS), of(DUO_CPUS)))
        self.assertIsNone(p.refusal(parse_list("1-7"), of("1-7")))


class Options(unittest.TestCase):
    ARGS = ["--emulate", "duo256m", "--stages", "14", "--P", "16", "--nodes", "240"]

    def test_mode_from_the_options(self):
        self.assertTrue(cli.options(self.ARGS, checking=False).padding.slept)                # the default
        self.assertTrue(cli.options(self.ARGS + ["--pad-sleep"], checking=False).padding.slept)
        self.assertFalse(cli.options(self.ARGS + ["--pad-spin"], checking=False).padding.slept)
        self.assertFalse(cli.options(["--emulate", "host"], checking=False).padding.slept)   # nothing padded
        for bad in (["--pad-sleep", "--pad-spin"], ["--emulate", "host", "--pad-spin"]):
            with self.assertRaises(SystemExit):
                cli.options(self.ARGS[2:] + bad if "host" in bad else self.ARGS + bad, checking=False)

    def cpus(self, args):
        a = cli.options(self.ARGS + args, checking=False)
        with (mock.patch("emulator.cgroup.limits", return_value=("0-7,32-39", None)),
              mock.patch("emulator.cpus.topology", side_effect=lambda cs: {c: host64()[c] for c in cs})):
            cli.cpus_of(a)
        return a

    def test_slept_default(self):
        a = self.cpus([])
        self.assertEqual(a.cpus, "1-7")
        self.assertIn("default", a.cpus_why)

    def test_spun_default(self):
        self.assertEqual(self.cpus(["--pad-spin"]).cpus, DUO_CPUS)

    def test_slept_refuses_siblings(self):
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
    """the device's numbers a node is charged by come from emulator/devices.py through the plan's lines"""

    def test_lines(self):
        self.assertEqual(padding_lines("duo256m", 1, True), ["pad 21.4 21.4 0.4 sleep", "cache_kib 512"])
        self.assertEqual(padding_lines("duo256m", 1, False)[0], "pad 21.4 21.4 0.4")
        self.assertEqual(padding_lines("host", 1, True), [])

    def plan(self, args):
        """the plan's lines experiments.run writes for args, on a made-up place of the device's padding"""
        a = cli.options(self.ARGS + args, checking=False)
        place = mock.Mock(multicast="1 0", pad=padding_lines(a.emulate, 1, a.padding.slept),
                          ip=lambda i: "10.0.0.1", leaf=lambda i: None)
        with tempfile.TemporaryDirectory() as d:
            return (Path(d) / cli.write_plan(a, Path(d), place, 0).name).read_text().splitlines()

    ARGS = Options.ARGS

    def test_plan(self):
        lines = self.plan([])
        self.assertFalse([x for x in lines if x.startswith("host_gbs")])   # no host number in the device's
        for want in ("pad 21.4 21.4 0.4 sleep", "cache_kib 512", "storage_mbs 20", "storage_ms 0.5"):
            self.assertIn(want, lines)
        self.assertIn("pad 21.4 21.4 0.4", self.plan(["--pad-spin"]))

    def test_l3_of_the_cache(self):
        """resctrl gives a node of the spun padding the ways of L3 that hold the cache the padding takes: one
        number, the device's"""
        self.assertEqual(topo.l3_ways_of(DEVICES["duo256m"].cache_kib, "x"), 1)
        # whole ways, the least that hold the cache: a change of the device's number only
        self.assertEqual([topo.l3_ways_of(k, "x") for k in (512, 2048, 2049, 3072, 4096)], [1, 1, 2, 2, 2])
        for bad in (0, -1):
            with self.assertRaises(topo.ConfigError):
                topo.l3_ways_of(bad, "x")
        cpus = list(range(8))
        info = {c: (0, c) for c in cpus}
        cfg = {"name": "t", "nodes": {"count": 2, "profile": "duo256m", "cpus": "0-1"},
               "profiles": {"duo256m": {"cpu": 1, "memory": "200M", "device": "duo256m"}},
               "emulation": {"rdt": True}}
        t = topo.build(cfg, {"cpus": cpus, "memory": None}, info)
        self.assertEqual(t["rdt"]["l3_ways"], 1)


if __name__ == "__main__":
    unittest.main()
