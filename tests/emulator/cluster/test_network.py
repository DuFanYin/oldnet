"""The emulated network (emulator/cluster/network.py): the graph (a /31 a node, to the router), the link a config gives,
checked and dilated, and what tc gets of it.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import ipaddress
import unittest
from dataclasses import replace

from emulator.cluster import network
from emulator.cluster.cluster import Downlink, LinkSpec, Shaping, Uplink
from emulator.cluster.names import WAN


class Network(unittest.TestCase):
    def test_a_link_each(self):
        """each node on a veth pair of its own to the router, both ends in one /31, the router's end its gateway; the
        static neighbours, each end the other"""
        links = network.build(5)
        for i, link in enumerate(links):
            self.assertEqual(
                (link.node.ns, link.node.dev, link.router.ns, link.router.dev), (f"n{i}", "eth0", WAN, f"n{i}")
            )
            self.assertEqual(
                ipaddress.ip_interface(f"{link.node.ip}/31").network,
                ipaddress.ip_interface(f"{link.router.ip}/31").network,
            )
        self.assertEqual(len({end.ip for link in links for end in (link.node, link.router)}), 10)
        nb = network.neighbours(links)
        gateway = links[2].router.ip
        self.assertEqual(nb["n2"], [(gateway, "eth0", network.mac_of(gateway))])
        self.assertEqual(
            nb[WAN], [(link.node.ip, f"n{i}", network.mac_of(link.node.ip)) for i, link in enumerate(links)]
        )

    def test_too_many(self):
        with self.assertRaises(ValueError):  # 32768 /31s in 10.1.0.0/16
            network.build(32769)


class Link(unittest.TestCase):
    def test_default_and_dilated(self):
        """the system's link unless given (device/network.h's), losses one at a time; dilated 2 times: rates halved,
        netem's delay the network's and the jitter's mean, doubled, and its spread the mean, doubled"""
        link = network.link_of({}, network.system_link())
        self.assertEqual(link, LinkSpec(up="20mbit", down="100mbit", delay="20ms", jitter="2ms", loss="0.1%", burst=1))
        self.assertEqual(
            network.dilate(link, 2),
            Shaping(
                Uplink(rate="10000000bit", delay="44000.0us", jitter="4000.0us", loss="0.1%", burst=1),
                Downlink(rate="50000000bit"),
            ),
        )

    def test_refused(self):
        for bad in (
            {"rate": "1gbit"},
            {"up": "fast"},
            {"delay": "20"},
            {"loss": "100%"},
            {"loss": "1"},
            {"burst": 0.5},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                network.link_of(bad, network.system_link())

    def test_netem(self):
        """the uplink: the delay and its spread, the loss at random or in runs (Gilbert's model, as the simulator draws
        it: into the bad state at loss / (1 - loss) / burst, out at 1 / burst), the rate; the downlink: its rate"""
        up = network.dilate(network.link_of({}, network.system_link()), 1).up
        self.assertEqual(network.up_args(up), "limit 100000 delay 22000.0us 2000.0us loss random 0.1% rate 20000000bit")
        self.assertEqual(
            network.up_args(replace(up, loss="0%")), "limit 100000 delay 22000.0us 2000.0us rate 20000000bit"
        )
        self.assertEqual(
            network.up_args(replace(up, loss="1%")),
            "limit 100000 delay 22000.0us 2000.0us loss random 1% rate 20000000bit",
        )
        self.assertEqual(
            network.up_args(replace(up, loss="1%", burst=4)),
            "limit 100000 delay 22000.0us 2000.0us loss gemodel 0.252525% 25.000000% rate 20000000bit",
        )
        self.assertEqual(
            network.up_args(replace(up, jitter="0.0us", loss="0%")), "limit 100000 delay 22000.0us rate 20000000bit"
        )
        self.assertEqual(network.down_args(Downlink("100000000bit")), "limit 100000 rate 100000000bit")


if __name__ == "__main__":
    unittest.main()
