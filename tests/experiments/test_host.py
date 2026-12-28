"""The CPUs a run takes of this host (experiments.run.host, placement.default_cpus).

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import unittest
from unittest import mock

from common.ranges import parse_list
from experiments.run import host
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


class Chosen(unittest.TestCase):
    """the nodes' CPUs, on a made-up container of CCD 0"""

    def cpus(self, given):
        with (mock.patch.object(host, "limits", return_value=("0-7,32-39", None)),
              mock.patch.object(host, "ccd_and_core_of", side_effect=lambda cs: {c: host64()[c] for c in cs})):
            return host.choose_cpus(given)

    def test_default(self):
        chosen = self.cpus(None)
        self.assertEqual((chosen.text, chosen.cpus()), ("1-7", list(range(1, 8))))
        self.assertIn("default", chosen.why)

    def test_given(self):
        """taken as they are, both threads of a core too (the device's time is not the host's CPU)"""
        for given in ("2-5", "1-3,33"):
            self.assertEqual(self.cpus(given), host.NodeCpus(given, "given"))

    def test_refused(self):
        for given in ("", "x"):
            with self.assertRaises(SystemExit):
                self.cpus(given)


if __name__ == "__main__":
    unittest.main()
