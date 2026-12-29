"""experiments.run's nodes of several kinds of device (--kind): what is said, the plan's lines, and the emulator's
nodes.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import unittest
from pathlib import Path

from emulator.cluster.config import to_toml
from experiments.run import kinds, options
from experiments.run.host import NodeCpus
from experiments.run.launchers import HostShare, emulated_places
from experiments.run.plan_file import nominal_memory, plan_lines


class Kinds(unittest.TestCase):
    ARGS = ["--emulate", "duo256m", "--stages", "2", "--shards-per-stage", "2", "--replication", "2", "--cpus", "1-4"]
    DEVICE = {"pad": "pad 17 17 0.5", "core": "core 20000 10000 3200 7000"}

    def plan(self, *said):
        o = options.parse([*self.ARGS, *said])
        return o, plan_lines(o, Path("/run"), nominal_memory(o))

    def test_plan(self):
        """a line for each thing a kind has other than the nominal device, and its name on its nodes' lines; the other
        lines, and every line of a run with no kind, as without"""
        _, alike = self.plan()
        _, lines = self.plan("--kind", "old:3,5-6:storage-mbs=10", "--kind", "small:1:mem-mb=150,storage-ms=0")
        self.assertEqual(
            [x for x in lines if x not in alike],
            [
                "device old storage_mbs 10",
                "device small memory 150",
                "device small storage_ms 0",
                "node 1 127.0.0.1 7101 small",
                "node 3 127.0.0.1 7103 old",
                "node 5 127.0.0.1 7105 old",
                "node 6 127.0.0.1 7106 old",
            ],
        )
        self.assertEqual(len(lines), len(alike) + 3)

    def test_slow(self):
        """twice as slow: half the clock (18 host ns to the ns: 36), half the bandwidth, twice the core's costs, a
        message's instructions as many; a bandwidth said is that; without a core charged, none"""

        def of(**has):
            return kinds.cpu_lines(kinds.Kind("k", (0,), has), self.DEVICE)

        self.assertEqual(of(slow=2), ["pad 35 35 0.25", "core 40000 20000 6400 7000"])
        self.assertEqual(of(**{"slow": 2, "mem-gbs": 0.5}), ["pad 35 35 0.5", "core 40000 20000 6400 7000"])
        self.assertEqual(of(**{"mem-gbs": 0.1}), ["pad 17 17 0.1"])
        self.assertEqual(of(**{"mem-mb": 100}), [])
        self.assertEqual(
            kinds.cpu_lines(kinds.Kind("k", (0,), {"slow": 3}), {"pad": "pad 17 17 0.6"}), ["pad 53 53 0.2"]
        )

    def test_memory(self):
        """each node's cgroup its kind's memory, whole MiB; the requesters' and the probe ends' the nominal device's"""
        o, _ = self.plan("--kind", "small:1:mem-mb=150.5", "--kind", "old:3:slow=2", "--node-mem", "180")
        share = HostShare(NodeCpus(o.cpus, "given"), nominal_memory(o), 8, 0)
        places = emulated_places(o, share, {c: (0, c) for c in range(1, 5)}, Path("/run"))
        cfg = places.config
        self.assertEqual(
            {p: cfg["profiles"][p]["memory"] for p in cfg["profiles"]},
            {"nominal": "180M", "small": "151M", "old": "180M"},
        )
        names = cfg["nodes"]["profile"]
        self.assertEqual({i: p for i, p in enumerate(names) if p != "nominal"}, {1: "small", 3: "old"})
        self.assertEqual(len(names), o.N + 1 + len(places.probes))
        to_toml(cfg)

    def test_refused(self):
        for said, why in {
            "old": "NAME:NODES",
            "old:1:slow": "NAME:NODES",
            "old:8:slow=2": "nodes 0 to 7",
            "nominal:1:slow=2": "a name of its own",
            "a b:1:slow=2": "a name of its own",
            "old:1:speed=2": "speed: not one of",
            "old:1:slow=0": "slow: more than 0",
            "old:1:storage-mbs=-1": "storage-mbs: 0 or more",
            "old:1:mem-mb=1,mem-mb=2": "said twice",
            "old:1:mem-gbs=nan": "NAME:NODES",
        }.items():
            with self.assertRaises(SystemExit, msg=said) as e:
                self.plan("--kind", said)
            self.assertIn(why, str(e.exception))
        with self.assertRaisesRegex(SystemExit, "node 1 is of old already"):
            self.plan("--kind", "old:0-1:slow=2", "--kind", "small:1:mem-mb=150")
        with self.assertRaisesRegex(SystemExit, "fits is every node's memory"):
            self.plan("--kind", "small:1:mem-mb=150", "--node-mem", "fits")
        with self.assertRaisesRegex(SystemExit, "emulates none"):
            options.parse(["--emulate", "host", "--stages", "2", "--kind", "old:0:slow=2"])
        with self.assertRaisesRegex(SystemExit, "the emulator's"):
            options.parse(["--stages", "2", "--kind", "old:0:storage-ms=2"])


if __name__ == "__main__":
    unittest.main()
