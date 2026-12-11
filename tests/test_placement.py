"""experiments.run's placement on made-up CPU topologies: placement() (padding spun) and placement_slept(), the
emulator's size for them, the run's own CPUs.

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import math
import unittest
from fractions import Fraction

from emulator.cpus import order
from emulator.stats import parse_list
from experiments.run.placement import (
    DUO_CPUS,
    EXTRA_ROWS,
    NoRoom,
    emulated_nodes,
    interleaved,
    placement,
    placement_slept,
    runner_cpus,
)


def host64():
    """{cpu: (ccd, core)} of a host like this one: 32 cores in 4 CCDs of 8, cpu c and c + 32 on core c"""
    return {c: ((c % 32) // 8, c % 32) for c in range(64)}


def slots(cpus, core_of, n, extra_rows):
    """the emulator's nodes for n processes on cpus, as experiments.run brings them up: the CPU of each"""
    count, share = emulated_nodes(n, len(cpus), extra_rows)
    return interleaved(order(cpus, core_of, "spread"), count), count, share


def stages(N, S, P):
    out = {}
    for n in range(N):
        out.setdefault((n % S) // P, []).append(n)
    return out


class Common:
    def assert_placed_once(self, slot, N, clients, total):
        self.assertEqual(len(slot), N)
        self.assertNotIn(None, slot)
        self.assertEqual(len(set(slot)), N, "two nodes in one of the emulator's nodes")
        for s in slot:
            self.assertTrue(0 <= s < total)
            self.assertFalse(N <= s < N + clients, "a node in a client's place")


class Slept(unittest.TestCase, Common):
    def check(self, cpus, N, S, P, clients):
        core_of = host64()
        cpu, total, _ = slots(cpus, core_of, N + clients, 0)
        slot, most = placement_slept(cpu, N, S, P, clients)
        self.assert_placed_once(slot, N, clients, total)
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
        # 240 nodes of 14 stages of 16 and a client on 7 threads: no rows more than needed
        cpus = parse_list("1-7")
        _, total, share = slots(cpus, host64(), 241, 0)
        self.assertEqual(total, 245)
        self.assertEqual(share, Fraction(1, 35))
        _, most = self.check(cpus, 240, 224, 16, 1)
        self.assertEqual(most, 5)       # stage 0: 32 nodes on 7 threads

    def test_forty_five_threads_with_siblings(self):
        self.check(parse_list(DUO_CPUS), 512, 224, 16, 4)

    def test_no_room(self):
        cpu = [1, 2, 3, 1, 2, 3, 1, 2]      # 8 of the emulator's nodes for 9 node processes
        with self.assertRaises(NoRoom):
            placement_slept(cpu, 9, 3, 3, 0)


class Spun(unittest.TestCase, Common):
    def check(self, cpus, N, S, P, clients):
        core_of = host64()
        cpu, total, _ = slots(cpus, core_of, N + clients, EXTRA_ROWS)
        slot, shared, pairs = placement(cpu, core_of, N, S, P, clients)
        self.assert_placed_once(slot, N, clients, total)
        self.assertEqual(shared, 0)
        for g, ns in stages(N, S, P).items():
            core = {n: core_of[cpu[slot[n]]] for n in ns}
            thread = {}
            for n in ns:
                thread.setdefault(cpu[slot[n]], []).append(n)
            for n in ns:
                if n < S:       # a first node: alone on its core among its stage's nodes
                    self.assertEqual(sum(1 for m in ns if core[m] == core[n]), 1, f"stage {g}: first node {n}")
            for t, on in thread.items():
                self.assertLessEqual(len(on), 2, f"stage {g}: three nodes on thread {t}")
                if len(on) == 2:
                    self.assertIn(sorted(on), [sorted(p) for p in pairs])
        return pairs

    def test_forty_five_threads_240_nodes(self):
        self.assertEqual(self.check(parse_list(DUO_CPUS), 240, 224, 16, 1), [])

    def test_forty_five_threads_512_nodes(self):
        pairs = self.check(parse_list(DUO_CPUS), 512, 224, 16, 4)
        self.assertTrue(pairs)          # stages 0-3 have 48 nodes for 45 threads
        for p in pairs:
            self.assertTrue(all(n >= 224 for n in p), "a first node in a pair")

    def test_no_room(self):
        # one stage of 16 shards: 16 first nodes need 16 cores, 7 threads one per core have 7
        cpus = parse_list("1-7")
        cpu, _, _ = slots(cpus, host64(), 33, EXTRA_ROWS)
        with self.assertRaises(NoRoom):
            placement(cpu, host64(), 32, 16, 16, 1)


class Sizes(unittest.TestCase):
    def test_emulated_nodes(self):
        self.assertEqual(emulated_nodes(7, 7, EXTRA_ROWS), (7, 1))
        self.assertEqual(emulated_nodes(241, 45, EXTRA_ROWS)[0], (6 + EXTRA_ROWS) * 45)
        self.assertEqual(emulated_nodes(241, 45, 0)[0], 6 * 45)

    def test_runner_cpus(self):
        core_of = host64()
        container = parse_list("0-7,32-39")
        self.assertEqual(runner_cpus(container, parse_list("1-7"), core_of), [0, 32])
        self.assertEqual(runner_cpus(container, container, core_of), [])


if __name__ == "__main__":
    unittest.main()
