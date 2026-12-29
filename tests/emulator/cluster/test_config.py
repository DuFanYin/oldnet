"""The cluster built of a config: nodes of several profiles in one config.

docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import json
import tomllib
import unittest
from dataclasses import asdict
from fractions import Fraction

from emulator.cluster import build as building
from emulator.cluster import cluster as clusters
from emulator.cluster import placement
from emulator.cluster.config import Emulation, Nodes, nodes_config, to_toml
from emulator.cluster.network import system_link
from emulator.host.facts import HostFacts
from emulator.kernel import cgroup


def build(cfg, cpus=range(8)):
    """cfg laid out on a CCD of 8 cores of one thread each"""
    return building.build(cfg, HostFacts(list(cpus), 64 << 30, {c: (0, c) for c in cpus}), system_link())


class Profiles(unittest.TestCase):
    OWN = {
        "big": {"cpu": 2, "memory": "2G"},
        "half": {"cpu": 0.5, "memory": "512M"},
        "slow": {"cpu": 0.25, "memory": "200M"},
    }

    def test_each_node_gets_its_own(self):
        """its CPUs, its share of them and its memory by its own profile; what the cgroup is given follows; the TOML
        reads back as the config"""
        names = ["big", "half", "half", "slow", "half", "big", "slow"]
        cfg = nodes_config("mixed", Nodes(7, names, "0-7", profiles=self.OWN))
        self.assertEqual(tomllib.loads(to_toml(cfg)), cfg)
        t = build(cfg)
        self.assertEqual([n.cpus for n in t.nodes], ["0-1", "2", "2", "3", "3", "4-5", "6"])
        self.assertEqual([n.memory >> 20 for n in t.nodes], [2048, 512, 512, 200, 512, 2048, 200])
        self.assertEqual(
            [dict(v)["memory.max"] >> 20 for _, v in cgroup.settings(t)], [2048, 512, 512, 200, 512, 2048, 200]
        )
        self.assertEqual(
            {p.name: ids for p, ids in t.nodes_by_profile()}, {"big": [0, 5], "half": [1, 2, 4], "slow": [3, 6]}
        )

    def test_all_alike_is_one_profile(self):
        """a list of one name is that name: the same config, the same cluster"""
        one = nodes_config("alike", Nodes(4, self.OWN["half"], "0-7"))
        each = nodes_config("alike", Nodes(4, ["node"] * 4, "0-7", profiles={"node": self.OWN["half"]}))
        self.assertEqual(one, each)
        self.assertEqual(build(one), build({**one, "nodes": {**one["nodes"], "profile": ["node"] * 4}}))
        self.assertEqual([(p.name, ids) for p, ids in build(one).nodes_by_profile()], [("node", [0, 1, 2, 3])])

    def test_as_its_fields(self):
        """a cluster is what of() makes of its fields as JSON keeps them"""
        for cfg in (
            nodes_config("plain", Nodes(2, "pi5", "0-1")),
            nodes_config(
                "all",
                Nodes(
                    3,
                    ["a", "b", "b"],
                    "0-2",
                    profiles={"a": {"cpu": 1, "mem_bw": 10}, "b": {"cpu": 0.5, "mem_bw": 5}},
                ),
                emulation=Emulation(4, rdt=True, burn=True),
                storage={"dir": "/run/x", "each": "8M"},
            ),
        ):
            cluster = build(cfg)
            self.assertEqual(clusters.of(json.loads(json.dumps(asdict(cluster)))), cluster)

    def test_laid(self):
        """no node over the end of a CPU: what is left of one goes unused, and counts as needed"""
        half, quarter = Fraction(1, 2), Fraction(1, 4)
        self.assertEqual(placement.laid([half, Fraction(1), half]), ([0, 1, 2], Fraction(5, 2)))
        self.assertEqual(placement.laid([quarter, half, half]), ([0, quarter, 1], Fraction(3, 2)))
        cfg = nodes_config(
            "tight",
            Nodes(
                3,
                ["half", "whole", "half"],
                "0-1",
                profiles={"half": self.OWN["half"], "whole": {"cpu": 1, "memory": "1G"}},
            ),
        )
        with self.assertRaisesRegex(building.ConfigError, "3 nodes need 2.5 CPUs, but only 2"):
            build(cfg)


if __name__ == "__main__":
    unittest.main()
