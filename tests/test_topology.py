"""Runs on a topology of several switches: experiments.run's options for it, which access switch each of the
emulator's nodes goes under (placement.leaves_of()), and the emulator's network built from them (network.build()
with leaves).

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import ipaddress
import unittest

from emulator import network
from emulator.cpus import order
from emulator.stats import parse_list
from experiments.run import cli
from experiments.run.placement import DUO_CPUS, EXTRA_ROWS, emulated_nodes, interleaved, leaves_of, placement

LINK = {"rate": "1gbit", "delay": "0.2ms", "jitter": "0ms", "loss": "0%"}


def host64():
    """{cpu: (ccd, core)} of a host like this one: 32 cores in 4 CCDs of 8, cpu c and c + 32 on core c"""
    return {c: ((c % 32) // 8, c % 32) for c in range(64)}


def nodes(count):
    return [{"id": i, "ns": f"n{i}"} for i in range(count)]


class Leaves(unittest.TestCase):
    def check(self, slot, count, N, S, P, clients, k):
        leaf = leaves_of(slot, count, N, S, P, clients, k)
        self.assertEqual(len(leaf), count)
        self.assertNotIn(None, leaf)
        switches = -(-(S // P) // k)
        self.assertEqual(sorted(set(leaf)), list(range(switches)), "every switch has a node, no other")
        for n in range(N):
            self.assertEqual(leaf[slot[n]], ((n % S) // P) // k, f"node {n} not under its home stage's switch")
        for c in range(N, N + clients):
            self.assertEqual(leaf[c], 0)
        return leaf

    def test_one_each(self):
        # 4 stages of 2, 2 replicas and a spare, 2 clients: one of the emulator's nodes a process
        self.check(list(range(17)), 19, 17, 8, 2, 2, 1)

    def test_two_stages_a_switch(self):
        self.check(list(range(17)), 19, 17, 8, 2, 2, 2)

    def test_placed_by_threads(self):
        # the Duo's layout on 45 threads: the processes in the emulator's nodes as placement() puts them
        cpus = parse_list(DUO_CPUS)
        count, _ = emulated_nodes(241, len(cpus), EXTRA_ROWS)
        cpu = interleaved(order(cpus, host64(), "spread"), count)
        slot, _, _ = placement(cpu, host64(), 240, 224, 16, 1)
        leaf = self.check(slot, count, 240, 224, 16, 1, 1)
        taken = set(slot) | {240}
        idle = [sum(1 for s in range(count) if s not in taken and leaf[s] == x) for x in range(14)]
        self.assertLessEqual(max(idle) - min(idle), 1, "the idle nodes not spread evenly")

    def test_network_of_them(self):
        leaf = leaves_of(list(range(17)), 19, 17, 8, 2, 2, 1)
        for topology in ("tree", "leaf-spine", "ring"):
            ns = nodes(19)
            net = network.build(topology, ns, None, 2, LINK, LINK, lambda x: x, leaf)
            self.assertEqual(net["leaves"], 4)
            self.assertEqual([n["leaf"] for n in ns], leaf)
            for x in range(4):
                subnet = net["switches"][x]["subnet"]
                for n in ns:
                    if n["leaf"] == x:
                        self.assertEqual(n["gateway"], net["switches"][x]["gateway"])
                        self.assertIn(ipaddress.ip_address(n["ip"]), ipaddress.ip_network(subnet))


class Network(unittest.TestCase):
    def test_leaf_size_as_before(self):
        a, b = nodes(12), nodes(12)
        x = network.build("tree", a, 4, 0, LINK, LINK, lambda x: x)
        y = network.build("tree", b, None, 0, LINK, LINK, lambda x: x, [i // 4 for i in range(12)])
        self.assertEqual(x, y)
        self.assertEqual(a, b)

    def test_refused(self):
        with self.assertRaises(ValueError):     # switch 1 without a node
            network.build("tree", nodes(4), None, 0, LINK, LINK, lambda x: x, [0, 0, 2, 2])
        with self.assertRaises(ValueError):     # a star has one switch
            network.build("star", nodes(4), None, 0, LINK, LINK, lambda x: x, [0, 0, 1, 1])
        with self.assertRaises(ValueError):     # a ring of two switches
            network.build("ring", nodes(4), None, 0, LINK, LINK, lambda x: x, [0, 0, 1, 1])


class Options(unittest.TestCase):
    ARGS = ["--emulate", "host", "--stages", "4", "--P", "2", "--replicas", "2"]

    def test_default_star(self):
        a = cli.options(self.ARGS, checking=False)
        self.assertEqual(a.topology, "star")

    def test_fabric(self):
        a = cli.options(self.ARGS + ["--topology", "tree", "--fabric", "1gbit/0.3ms"], checking=False)
        self.assertEqual(a.fabric, {"rate": "1gbit", "delay": "0.3ms"})

    def refused(self, args):
        with self.assertRaises(SystemExit):
            cli.options(args, checking=False)

    def test_refused(self):
        self.refused(self.ARGS + ["--topology", "ring", "--leaf-stages", "2"])     # 2 switches
        self.refused(self.ARGS + ["--topology", "tree", "--leaf-stages", "4"])     # 1 switch
        self.refused(self.ARGS + ["--leaf-stages", "2"])                           # a star
        self.refused(self.ARGS + ["--topology", "tree", "--spines", "3"])          # not leaf-spine
        self.refused(self.ARGS + ["--topology", "tree", "--fabric", "1gbit"])
        self.refused(["--stages", "4", "--P", "2", "--topology", "tree"])          # not emulated


if __name__ == "__main__":
    unittest.main()
