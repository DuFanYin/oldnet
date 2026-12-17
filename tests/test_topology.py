"""Runs on a topology of several switches: experiments.run's options for it, which access switch each of the
emulator's nodes goes under (placement.domains_of()), and the emulator's network built from them (network.build()
with leaves).

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import ipaddress
import unittest

from emulator import network
from emulator.cpus import order
from emulator.stats import parse_list
from experiments.run import cli
from experiments.run.placement import default_cpus, domains_of, emulated_nodes, interleaved, place

LINK = {"rate": "1gbit", "delay": "0.2ms", "jitter": "0ms", "loss": "0%"}


def host64():
    """{cpu: (ccd, core)} of a host like this one: 32 cores in 4 CCDs of 8, cpu c and c + 32 on core c"""
    return {c: ((c % 32) // 8, c % 32) for c in range(64)}


def nodes(count):
    return [{"id": i, "ns": f"n{i}"} for i in range(count)]


class Domains(unittest.TestCase):
    def check(self, slot, count, N, D, requesters):
        sw = domains_of(slot, count, N, D, requesters)
        self.assertEqual(len(sw), count)
        self.assertNotIn(None, sw)
        domains = -(-N // D)
        switches = domains + (1 if requesters else 0)
        self.assertEqual(sorted(set(sw)), list(range(switches)), "every switch has a node, no other")
        for n in range(N):
            self.assertEqual(sw[slot[n]], n // D, f"node {n} not under its domain's switch")
        for c in range(N, N + requesters):
            self.assertEqual(sw[c], domains, "a requester not under the requesters' switch")
        return sw

    def test_a_stage_of_a_replica(self):
        # 4 stages of 2, 2 replicas and a spare, 2 requesters: one of the emulator's nodes a process
        self.check(list(range(17)), 19, 17, 2, 2)

    def test_a_replica(self):
        self.check(list(range(17)), 19, 17, 8, 2)

    def test_placed_by_threads(self):
        # the Duo's layout on the default threads: the processes in the emulator's nodes as place() puts them
        cpus = parse_list(default_cpus(host64())[0])
        count, _ = emulated_nodes(241, len(cpus))
        cpu = interleaved(order(cpus, host64(), "spread"), count)
        slot, _ = place(cpu, 240, 224, 16, 1)
        sw = self.check(slot, count, 240, 16, 1)
        taken = set(slot) | {240}
        idle = [sum(1 for s in range(count) if s not in taken and sw[s] == x) for x in range(15)]
        self.assertLessEqual(max(idle) - min(idle), 1, "the idle nodes not spread evenly")

    def test_network_of_them(self):
        sw = domains_of(list(range(17)), 19, 17, 4, 2)     # 5 domains and the requesters' switch
        for topology in ("tree", "leaf-spine", "ring"):
            ns = nodes(19)
            net = network.build(topology, ns, None, 2, LINK, LINK, lambda x: x, sw)
            self.assertEqual(net["leaves"], 6)
            self.assertEqual([n["leaf"] for n in ns], sw)
            for x in range(6):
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

    def test_domains(self):
        self.assertEqual(cli.options(self.ARGS + ["--topology", "tree"], checking=False).domain_size, 2)   # P
        # 3 domains of the 17 nodes, and the requesters' switch
        a = cli.options(self.ARGS + ["--topology", "ring", "--domain-size", "8"], checking=False)
        self.assertEqual(a.domain_size, 8)

    def test_fabric(self):
        a = cli.options(self.ARGS + ["--topology", "tree", "--fabric", "1gbit/0.3ms"], checking=False)
        self.assertEqual(a.fabric, {"rate": "1gbit", "delay": "0.3ms"})

    def refused(self, args):
        with self.assertRaises(SystemExit):
            cli.options(args, checking=False)

    def test_refused(self):
        self.refused(self.ARGS + ["--topology", "tree", "--domain-size", "17"])    # 17 nodes: one domain
        self.refused(self.ARGS + ["--topology", "tree", "--domain-size", "0"])
        self.refused(self.ARGS + ["--domain-size", "2"])                           # a star
        self.refused(self.ARGS + ["--topology", "tree", "--spines", "3"])          # not leaf-spine
        self.refused(self.ARGS + ["--topology", "tree", "--fabric", "1gbit"])
        self.refused(["--stages", "4", "--P", "2", "--topology", "tree"])          # not emulated


if __name__ == "__main__":
    unittest.main()
