"""experiments.run's emulated CPUs (placement.default_cpus, cli.cpus_of): the CPUs a run takes; the options; the
device's numbers the plan gives a node (model-info --device, through common.device), at the clock its costs were
measured at and with a message's work as the layout's profile has it; and where the prompts are found.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from common.device import device_lines
from emulator.host import parse_list
from experiments.llama import model_check
from experiments.run import cli
from experiments.run.placement import default_cpus
from experiments.run.procs import core_ghz_of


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
    ARGS = ["--emulate", "duo256m", "--stages", "14", "--shards-per-stage", "16", "--nodes", "240"]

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
        a = cli.options(["--stages", "2", "--shards-per-stage", "2"], checking=False)
        self.assertEqual((a.storage_mbs, a.storage_ms), (0, 0))
        a = cli.options(["--stages", "2", "--shards-per-stage", "2", "--storage-mbs", "200"], checking=False)
        self.assertEqual((a.storage_mbs, a.storage_ms), (200, 0))


class DeviceSpec(unittest.TestCase):
    """the device's numbers a node is charged by come from device/spec.h (model-info --device) through the plan's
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
        a = cli.options(self.ARGS, checking=False)
        self.assertEqual(cli.device_of(a, ghz)["pad"], "pad 17 17 0.5")
        self.assertEqual(cli.device_of(a, ghz)["core"], a.device["core"])

    def test_message(self):
        """a message's work is reckoned as the layout's profile has it, what a simulation of the layout charges; a
        layout with no profile, or a device whose core is not charged: none"""
        profile = (cli.ROOT / "simulator/profiles/qwen4-20x16.txt").read_text()
        n = next(line.split()[1] for line in profile.splitlines() if line.startswith("work_message "))
        layout = ["--emulate", "duo256m", "--stages", "20", "--shards-per-stage", "16", "--replication", "2"]
        self.assertEqual(cli.options(layout, checking=False).device["core"], f"core 23926 10536 3200 {n}")
        self.assertEqual(cli.options(self.ARGS, checking=False).device["core"], "core 23926 10536 3200 0")
        self.assertNotIn("core", cli.options([*layout, "--no-core"], checking=False).device)

    def test_prompts_of_another_checkout(self):
        """llama.cpp's reference outputs are the main checkout's when a worktree has none of its own"""
        with tempfile.TemporaryDirectory() as d:
            here, main = Path(d) / "tree", Path(d) / "main"
            name = model_check.ref_named("m-00001-of-00003.gguf", "-p1").name
            for c in (here, main):
                c.mkdir()
            with mock.patch.object(model_check, "checkouts", return_value=[here, main]):
                # to be made here; then the main one's, until this one has its own
                self.assertEqual(model_check.ref_dir("m-00001-of-00003.gguf", 1), here / "runs/ref" / name)
                for c in (main, here):
                    (c / "runs/ref" / name).mkdir(parents=True)
                    (c / "runs/ref" / name / "tokens.txt").write_text("prompt 1 2 3\n")
                    self.assertEqual(model_check.ref_dir("m-00001-of-00003.gguf", 1), c / "runs/ref" / name)
                self.assertEqual(cli.prompt_tokens("p1", "m-00001-of-00003.gguf"), [1, 2, 3])
            with mock.patch("experiments.ROOT", here):
                from experiments import checkouts
                self.assertEqual(checkouts(), [here])
                (here / ".git").write_text(f"gitdir: {main}/.git/worktrees/tree\n")
                self.assertEqual(checkouts(), [here, main.resolve()])

    def plan(self, args):
        """the plan's lines experiments.run writes for args, on a made-up place of the device's padding"""
        a = cli.options(self.ARGS + args, checking=False)
        launcher = mock.Mock(pad=cli.cpu_lines(a.device), ip=lambda i: "10.0.0.1")
        with tempfile.TemporaryDirectory() as d:
            return (Path(d) / cli.write_plan(a, Path(d), launcher, 0).name).read_text().splitlines()

    ARGS = Options.ARGS

    def test_plan(self):
        lines = self.plan([])
        self.assertFalse([x for x in lines if x.startswith("host_gbs")])   # no host number in the device's
        for want in ("pad 20.9504 20.9504 0.5", "cache_kib 2048", "core 23926 10536 3200 0", "storage_mbs 20",
                     "storage_ms 0.5", "storage_gb 32", "socket_max 4194304 4194304", "link_up_mbit 20",
                     "link_down_mbit 100", "link_delay_ms 20", "link_jitter_ms 2", "link_loss 0.001"):
            self.assertIn(want, lines)
        self.assertFalse([x for x in lines if x.startswith("multicast")])
        # the budget's plan and the calibration's (no place) take the device's memory and core as the run's does: the
        # layout's splits and division are reckoned by them (model/costs/splits.h)
        with tempfile.TemporaryDirectory() as d:
            unplaced = cli.plan_lines(cli.options(self.ARGS, checking=False), Path(d))
        self.assertIn("core 23926 10536 3200 0", unplaced)
        self.assertEqual([x.split()[-1] for x in unplaced if x.startswith("pad ")], ["0.5"])
        # the network's facts are the plan's lines, not settings: its links (its datagrams are the least MTU's,
        # everywhere alike: device/network.h)
        self.assertIn("link_up_mbit 10", self.plan(["--up-mbit", "10"]))
        self.assertFalse([x for x in lines if x.startswith("set link_") or x.startswith("datagram_max")])
        # emulated, tc netem gives the links their rates and delay; on the host they have none: no delay, and the
        # uplink's rate only the protocol's own pace (protocol/node/messages.cpp, Node::send_ready_pieces), as
        # everywhere
        on_host = cli.options(["--stages", "2", "--shards-per-stage", "2"], checking=False)
        with tempfile.TemporaryDirectory() as d:
            host_lines = cli.plan_lines(on_host, Path(d))
            self.assertIn("link_delay_ms 0", host_lines)
            self.assertIn("link_up_mbit 20", host_lines)

    def test_dilation(self):
        """--dilation D, emulated only, 1 or more: the run's plan says it, with its origin (log_t0); a plan with no
        origin (the budget's) says nothing of it"""
        a = cli.options(self.ARGS + ["--dilation", "2"], checking=False)
        launcher = mock.Mock(pad=cli.cpu_lines(a.device), ip=lambda i: "10.0.0.1")
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("dilation 2", cli.plan_lines(a, Path(d), launcher, 5))
            self.assertFalse([x for x in cli.plan_lines(a, Path(d), launcher, 0) if x.startswith("dilation")])
        self.assertFalse([x for x in self.plan([]) if x.startswith("dilation")])
        with self.assertRaises(SystemExit):
            cli.options(self.ARGS + ["--dilation", "0.5"], checking=False)
        with self.assertRaises(SystemExit):
            cli.options(["--stages", "2", "--shards-per-stage", "2", "--dilation", "2"], checking=False)

    def test_no_bandwidth_groups(self):
        """the emulator caps no padded node's memory (the padding charges the device's): experiments.run brings it
        up with no resctrl group (those are for nodes that are not padded, the baseline's) and a burner on each
        thread, and with a storage each in memory, under the run's directory"""
        from emulator import config
        from experiments.run import procs
        a = cli.options(self.ARGS, checking=False)
        a.cpus = "1-23"
        a.node_storage = 8      # MiB: main()'s, of the prompts' tokens
        seen = []

        def build(cfg, limits, cpu_info, link):
            seen.append(cfg)
            raise config.ConfigError("enough")

        with mock.patch("emulator.config.build", side_effect=build), self.assertRaises(SystemExit):
            with procs.launcher_of(a, "/runs/a-run", None, []):
                pass
        self.assertEqual(seen[0]["emulation"], {"dilation": 1, "rdt": False, "burn": True})
        self.assertEqual(seen[0]["storage"], {"dir": "/runs/a-run", "each": "8192K"})

if __name__ == "__main__":
    unittest.main()
