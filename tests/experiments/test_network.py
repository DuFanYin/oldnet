"""The emulated network and a run's options for it: the graph emulator/network.py builds (a /31 a node, to the router),
the link a config gives, checked and dilated, and what tc gets of it (emulator/network.py), and
experiments.run's network options.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import ipaddress
import unittest

from emulator import network, system_link
from experiments.run import cli
from experiments.run.procs import network_of


def nodes(count):
    return [{"id": i, "ns": f"n{i}"} for i in range(count)]


class Network(unittest.TestCase):
    def test_a_link_each(self):
        """each node on a veth pair of its own to the router, both ends in one /31, the router's end its gateway; the
        static neighbours, each end the other"""
        ns = nodes(5)
        net = network.build(ns)
        self.assertEqual(net["prefixlen"], 31)
        for n, ln in zip(ns, net["links"], strict=True):
            node, router = ln["ends"]
            self.assertEqual((node["ns"], node["dev"], router["ns"], router["dev"]),
                             (n["ns"], "eth0", network.WAN, f"n{n['id']}"))
            self.assertEqual((n["ip"], n["gateway"]), (node["ip"], router["ip"]))
            self.assertEqual(ipaddress.ip_interface(f"{node['ip']}/31").network,
                             ipaddress.ip_interface(f"{router['ip']}/31").network)
        self.assertEqual(len({n["ip"] for n in ns} | {n["gateway"] for n in ns}), 10)
        nb = network.neighbours(net)
        self.assertEqual(nb["n2"], [(ns[2]["gateway"], "eth0", network.mac_of(ns[2]["gateway"]))])
        self.assertEqual(sorted(nb[network.WAN]), sorted((n["ip"], f"n{n['id']}", network.mac_of(n["ip"])) for n in ns))

    def test_too_many(self):
        with self.assertRaises(ValueError):     # 32768 /31s in 10.1.0.0/16
            network.build(nodes(32769))


class Link(unittest.TestCase):
    def test_default_and_dilated(self):
        """the system's link unless given (device/network.h's), losses one at a time; dilated 2 times: rates halved,
        netem's delay the network's and the jitter's mean, doubled, and its spread the mean, doubled"""
        link = network.link_of({}, system_link())
        self.assertEqual(link, {"up": "20mbit", "down": "100mbit", "delay": "20ms", "jitter": "2ms", "loss": "0.1%",
                                "burst": 1})
        self.assertEqual(network.dilate(link, 2), {
            "up": {"rate": "10000000bit", "delay": "44000.0us", "jitter": "4000.0us", "loss": "0.1%", "burst": 1},
            "down": {"rate": "50000000bit"}})

    def test_refused(self):
        for bad in ({"rate": "1gbit"}, {"up": "fast"}, {"delay": "20"}, {"loss": "100%"}, {"loss": "1"},
                    {"burst": 0.5}):
            with self.assertRaises(ValueError, msg=str(bad)):
                network.link_of(bad, system_link())

    def test_netem(self):
        """the link up: the delay and its spread, the loss at random or in runs (Gilbert's model, as the simulator draws
        it: into the bad state at loss / (1 - loss) / burst, out at 1 / burst), the rate; the link down: its rate"""
        up = network.dilate(network.link_of({}, system_link()), 1)["up"]
        self.assertEqual(network.up_args(up), "limit 100000 delay 22000.0us 2000.0us loss random 0.1% rate 20000000bit")
        self.assertEqual(network.up_args(dict(up, loss="0%")), "limit 100000 delay 22000.0us 2000.0us rate 20000000bit")
        self.assertEqual(network.up_args(dict(up, loss="1%")),
                         "limit 100000 delay 22000.0us 2000.0us loss random 1% rate 20000000bit")
        self.assertEqual(network.up_args(dict(up, loss="1%", burst=4)),
                         "limit 100000 delay 22000.0us 2000.0us loss gemodel 0.252525% 25.000000% rate 20000000bit")
        self.assertEqual(network.up_args(dict(up, jitter="0.0us", loss="0%")),
                         "limit 100000 delay 22000.0us rate 20000000bit")
        self.assertEqual(network.down_args({"rate": "100000000bit"}), "limit 100000 rate 100000000bit")


class Options(unittest.TestCase):
    ARGS = ["--emulate", "host", "--stages", "4", "--shards-per-stage", "2", "--replication", "2"]

    def test_default(self):
        """the network's link, on the host too (its rates the runtime paces to)"""
        for args in (self.ARGS, ["--stages", "4", "--shards-per-stage", "2"]):
            a = cli.options(args, checking=False)
            self.assertEqual((a.up_mbit, a.down_mbit, a.delay_ms, a.jitter_ms, a.loss, a.burst),
                             (20, 100, 20, 2, "0.1%", 1))

    def test_given(self):
        a = cli.options(self.ARGS + ["--up-mbit", "10", "--delay-ms", "50", "--jitter-ms", "0", "--loss", "1%",
                                     "--burst", "4"], checking=False)
        self.assertEqual(network_of(a), {"up": "10mbit", "down": "100mbit", "delay": "50ms", "jitter": "0ms",
                                         "loss": "1%", "burst": 4})

    def refused(self, args):
        with self.assertRaises(SystemExit):
            cli.options(args, checking=False)

    def test_refused(self):
        self.refused(self.ARGS + ["--up-mbit", "0"])
        self.refused(self.ARGS + ["--burst", "0.5"])
        self.refused(self.ARGS + ["--delay-ms", "-1"])
        for emulated in (["--delay-ms", "5"], ["--jitter-ms", "1"], ["--loss", "1%"], ["--burst", "2"]):
            self.refused(["--stages", "4", "--shards-per-stage", "2"] + emulated)       # not emulated


if __name__ == "__main__":
    unittest.main()
