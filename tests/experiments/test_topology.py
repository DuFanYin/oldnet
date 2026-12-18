"""Runs on a tree of switches: experiments.run's options for it, which access switch each of the emulator's nodes goes
under (placement.racks_of()), and the emulator's network built from them (network.build() with leaves), its routes
and paths.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import ipaddress
import unittest

from emulator import network
from emulator.cpus import order
from emulator.stats import parse_list
from experiments.run import cli
from experiments.run.placement import default_cpus, emulated_nodes, interleaved, place, racks_of

LINK = {"rate": "1gbit", "delay": "0.2ms", "jitter": "0ms", "loss": "0%"}


def host64():
    """{cpu: (ccd, core)} of a host like this one: 32 cores in 4 CCDs of 8, cpu c and c + 32 on core c"""
    return {c: ((c % 32) // 8, c % 32) for c in range(64)}


def nodes(count):
    return [{"id": i, "ns": f"n{i}"} for i in range(count)]


class Racks(unittest.TestCase):
    def check(self, slot, count, N, D, requesters):
        sw = racks_of(slot, count, N, D, requesters)
        self.assertEqual(len(sw), count)
        self.assertNotIn(None, sw)
        racks = -(-N // D)
        switches = racks + (1 if requesters else 0)
        self.assertEqual(sorted(set(sw)), list(range(switches)), "every switch has a node, no other")
        for n in range(N):
            self.assertEqual(sw[slot[n]], n // D, f"node {n} not under its rack's switch")
        for c in range(N, N + requesters):
            self.assertEqual(sw[c], racks, "a requester not under the requesters' switch")
        return sw

    def test_racks_of_a_stage(self):
        # 4 stages of 2, replication 2 and a spare, 2 requesters: one of the emulator's nodes a process
        self.check(list(range(17)), 19, 17, 2, 2)

    def test_racks_of_a_copy(self):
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
        sw = racks_of(list(range(17)), 19, 17, 4, 2)     # 5 racks and the requesters' switch
        ns = nodes(19)
        net = network.build("tree", ns, None, LINK, LINK, lambda x: x, sw)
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
        x = network.build("tree", a, 4, LINK, LINK, lambda x: x)
        y = network.build("tree", b, None, LINK, LINK, lambda x: x, [i // 4 for i in range(12)])
        self.assertEqual(x, y)
        self.assertEqual(a, b)

    def test_routes_through_the_core(self):
        ns = nodes(12)
        net = network.build("tree", ns, 4, LINK, LINK, lambda x: x)
        fabric = {ln["ends"][0]["ns"]: ln for ln in net["links"] if ln["kind"] == "fabric"}
        self.assertEqual(sorted(fabric), ["leaf0", "leaf1", "leaf2"])
        for x in range(3):
            leaf, core = fabric[f"leaf{x}"]["ends"]
            self.assertEqual(core["ns"], network.CORE)
            self.assertEqual(net["routes"][leaf["ns"]], {"default": core["ip"]})
            self.assertEqual(net["routes"][network.CORE][net["switches"][x]["subnet"]], leaf["ip"])
        self.assertEqual(len(net["routes"][network.CORE]), 3)
        self.assertEqual([ln["kind"] for ln in network.path(net, ns, 0, 1)], ["access"] * 2)
        between = network.path(net, ns, 0, 11)
        self.assertEqual([ln["kind"] for ln in between], ["access", "fabric", "fabric", "access"])
        self.assertEqual(between[1:3], [fabric["leaf0"], fabric["leaf2"]])
        star = network.build("star", nodes(12), None, LINK, None, lambda x: x)
        self.assertEqual(star["routes"], {"leaf0": {}})

    def test_refused(self):
        with self.assertRaises(ValueError):     # switch 1 without a node
            network.build("tree", nodes(4), None, LINK, LINK, lambda x: x, [0, 0, 2, 2])
        with self.assertRaises(ValueError):     # a star has one switch
            network.build("star", nodes(4), None, LINK, LINK, lambda x: x, [0, 0, 1, 1])
        with self.assertRaises(ValueError):     # no such topology
            network.build("ring", nodes(4), 2, LINK, LINK, lambda x: x)


class Options(unittest.TestCase):
    ARGS = ["--emulate", "host", "--stages", "4", "--P", "2", "--replication", "2"]

    def test_default_star(self):
        a = cli.options(self.ARGS, checking=False)
        self.assertEqual(a.topology, "star")

    def test_racks(self):
        self.assertEqual(cli.options(self.ARGS + ["--topology", "tree"], checking=False).rack_size, 2)   # P
        # 3 racks of the 17 nodes, and the requesters' switch
        a = cli.options(self.ARGS + ["--topology", "tree", "--rack-size", "8"], checking=False)
        self.assertEqual(a.rack_size, 8)

    def test_fabric(self):
        a = cli.options(self.ARGS + ["--topology", "tree", "--fabric", "1gbit/0.3ms"], checking=False)
        self.assertEqual(a.fabric, {"rate": "1gbit", "delay": "0.3ms"})

    def refused(self, args):
        with self.assertRaises(SystemExit):
            cli.options(args, checking=False)

    def test_refused(self):
        self.refused(self.ARGS + ["--topology", "tree", "--rack-size", "17"])    # 17 nodes: one rack
        self.refused(self.ARGS + ["--topology", "tree", "--rack-size", "0"])
        self.refused(self.ARGS + ["--rack-size", "2"])                           # a star
        self.refused(self.ARGS + ["--topology", "tree", "--fabric", "1gbit"])
        self.refused(["--stages", "4", "--P", "2", "--topology", "tree"])          # not emulated


if __name__ == "__main__":
    unittest.main()
