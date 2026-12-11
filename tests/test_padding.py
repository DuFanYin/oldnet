"""experiments.run's padding modes (placement.Padding): the CPUs they take, what they refuse, what follows from
them; and the options that choose one.

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import unittest
from unittest import mock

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
        self.assertEqual(p.plan_word, "")

    def test_slept(self):
        p = Padding(True)
        self.assertFalse(p.rdt("duo256m"))
        self.assertTrue(p.burn)
        self.assertEqual(p.extra_rows, 0)
        self.assertEqual(p.plan_word, " sleep")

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
        a = cli.options(self.ARGS + ["--pad-sleep", "--cpus", "1-7"], checking=False)
        self.assertTrue(a.padding.slept)
        self.assertFalse(cli.options(self.ARGS, checking=False).padding.slept)

    def cpus(self, args):
        a = cli.options(self.ARGS + args, checking=False)
        with (mock.patch("emulator.cgroup.limits", return_value=("0-7,32-39", None)),
              mock.patch("emulator.cpus.topology", side_effect=lambda cs: {c: host64()[c] for c in cs})):
            cli.cpus_of(a)
        return a

    def test_slept_default(self):
        a = self.cpus(["--pad-sleep"])
        self.assertEqual(a.cpus, "1-7")
        self.assertIn("default", a.cpus_why)

    def test_spun_default(self):
        self.assertEqual(self.cpus([]).cpus, DUO_CPUS)

    def test_slept_refuses_siblings(self):
        with self.assertRaises(SystemExit) as e:
            self.cpus(["--pad-sleep", "--cpus", "1-3,33"])
        self.assertIn("both threads", str(e.exception))

    def test_given(self):
        a = self.cpus(["--pad-sleep", "--cpus", "2-5"])
        self.assertEqual((a.cpus, a.cpus_why), ("2-5", "given"))

    def test_faults(self):
        self.assertEqual(cli.faults(["kill:0-1,5@2", "stop:3@1-4"], 8),
                         [(1.0, "stop", 3), (2.0, "kill", 0), (2.0, "kill", 1), (2.0, "kill", 5), (4.0, "cont", 3)])
        for bad in ("kill:@2", "kill:x@2", "nap:1@2", "kill:9@1"):
            with self.assertRaises(SystemExit):
                cli.faults([bad], 8)


if __name__ == "__main__":
    unittest.main()
