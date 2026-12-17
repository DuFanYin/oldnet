"""experiments.run's placement on made-up CPU topologies: place(), the emulator's size for it, the run's own
CPUs.

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import math
import unittest
from fractions import Fraction

from emulator.cpus import order
from emulator.stats import parse_list
from experiments.run.placement import NoRoomError, calibration_core, emulated_nodes, interleaved, place, runner_cpus


def host64():
    """{cpu: (ccd, core)} of a host like this one: 32 cores in 4 CCDs of 8, cpu c and c + 32 on core c"""
    return {c: ((c % 32) // 8, c % 32) for c in range(64)}


def slots(cpus, core_of, n):
    """the emulator's nodes for n processes on cpus, as experiments.run brings them up: the CPU of each"""
    count, share = emulated_nodes(n, len(cpus))
    return interleaved(order(cpus, core_of, "spread"), count), count, share


def stages(N, S, P):
    out = {}
    for n in range(N):
        out.setdefault((n % S) // P, []).append(n)
    return out


class Common:
    def assert_placed_once(self, slot, N, requesters, total):
        self.assertEqual(len(slot), N)
        self.assertNotIn(None, slot)
        self.assertEqual(len(set(slot)), N, "two nodes in one of the emulator's nodes")
        for s in slot:
            self.assertTrue(0 <= s < total)
            self.assertFalse(N <= s < N + requesters, "a node in a requester's place")


class Place(unittest.TestCase, Common):
    def check(self, cpus, N, S, P, requesters):
        core_of = host64()
        cpu, total, _ = slots(cpus, core_of, N + requesters)
        slot, most = place(cpu, N, S, P, requesters)
        self.assert_placed_once(slot, N, requesters, total)
        worst = 0
        for g, ns in stages(N, S, P).items():
            on = {}
            for n in ns:
                on[cpu[slot[n]]] = on.get(cpu[slot[n]], 0) + 1
            self.assertLessEqual(max(on.values()), math.ceil(len(ns) / len(cpus)), f"stage {g} unevenly spread")
            worst = max(worst, max(on.values()))
        self.assertEqual(most, worst)
        return slot, most

    def test_seven_threads_one_per_core(self):
        # 240 nodes of 14 stages of 16 and a requester on 7 threads: no rows more than needed
        cpus = parse_list("1-7")
        _, total, share = slots(cpus, host64(), 241)
        self.assertEqual(total, 245)
        self.assertEqual(share, Fraction(1, 35))
        _, most = self.check(cpus, 240, 224, 16, 1)
        self.assertEqual(most, 5)       # stage 0: 32 nodes on 7 threads

    def test_twenty_three_threads_512_nodes(self):
        _, most = self.check(parse_list("1-23"), 512, 224, 16, 4)
        self.assertEqual(most, 3)       # stages 0-3: 48 nodes on 23 threads

    def test_no_room(self):
        cpu = [1, 2, 3, 1, 2, 3, 1, 2]      # 8 of the emulator's nodes for 9 node processes
        with self.assertRaises(NoRoomError):
            place(cpu, 9, 3, 3, 0)


class Sizes(unittest.TestCase):
    def test_emulated_nodes(self):
        self.assertEqual(emulated_nodes(7, 7), (7, 1))
        self.assertEqual(emulated_nodes(241, 45), (6 * 45, Fraction(1, 6)))

    def test_runner_cpus(self):
        core_of = host64()
        container = parse_list("0-7,32-39")
        self.assertEqual(runner_cpus(container, parse_list("1-7"), core_of), [0, 32])
        self.assertEqual(runner_cpus(container, container, core_of), [])

    def test_calibration_core(self):
        sib = {8: 40, 9: 41, 10: 42}
        # the quietest core by the busier of its threads; a busy other thread rules a core out
        seen = {8: 0.01, 40: 0.5, 9: 0.04, 41: 0.03, 10: 0.0, 42: 0.05}
        self.assertEqual(calibration_core([8, 9, 10], seen, sib, 0.1), 9)
        self.assertIsNone(calibration_core([8, 9], {8: 0.0, 40: 0.2, 9: 0.3, 41: 0.0}, sib, 0.1))
        self.assertEqual(calibration_core([8], {}, {8: None}, 0.1), 8)      # no other thread, nothing seen


if __name__ == "__main__":
    unittest.main()
