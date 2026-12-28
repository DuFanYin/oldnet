"""What a run is asked to be (experiments.run.options): the defaults, by the device emulated or the host, and what is
refused.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import unittest

from experiments.run import launchers, options


class Link(unittest.TestCase):
    ARGS = ["--emulate", "host", "--stages", "4", "--shards-per-stage", "2", "--replication", "2"]

    def test_default(self):
        """the network's link, on the host too (its rates the runtime paces to)"""
        for args in (self.ARGS, ["--stages", "4", "--shards-per-stage", "2"]):
            self.assertEqual(options.parse(args).link, options.LinkOptions(20, 100, 20, 2, "0.1%", 1))

    def test_given(self):
        a = options.parse(self.ARGS + ["--up-mbit", "10", "--delay-ms", "50", "--jitter-ms", "0", "--loss", "1%",
                                       "--burst", "4"])
        self.assertEqual(launchers.network_of(a), {"up": "10mbit", "down": "100mbit", "delay": "50ms", "jitter": "0ms",
                                         "loss": "1%", "burst": 4})

    def refused(self, args):
        with self.assertRaises(SystemExit):
            options.parse(args)

    def test_refused(self):
        self.refused(self.ARGS + ["--up-mbit", "0"])
        self.refused(self.ARGS + ["--burst", "0.5"])
        self.refused(self.ARGS + ["--delay-ms", "-1"])
        for emulated in (["--delay-ms", "5"], ["--jitter-ms", "1"], ["--loss", "1%"], ["--burst", "2"]):
            self.refused(["--stages", "4", "--shards-per-stage", "2"] + emulated)       # not emulated


class Storage(unittest.TestCase):
    ARGS = ["--emulate", "duo256m", "--stages", "14", "--shards-per-stage", "16", "--nodes", "240"]

    def test_storage(self):
        """the emulated device's storage unless given; none on this host unless given"""
        a = options.parse(self.ARGS)
        self.assertEqual((a.storage_mbs, a.storage_ms), (20, 0.5))
        a = options.parse(self.ARGS + ["--storage-mbs", "200", "--storage-ms", "0"])
        self.assertEqual((a.storage_mbs, a.storage_ms), (200, 0))
        a = options.parse(["--stages", "2", "--shards-per-stage", "2"])
        self.assertEqual((a.storage_mbs, a.storage_ms), (0, 0))
        a = options.parse(["--stages", "2", "--shards-per-stage", "2", "--storage-mbs", "200"])
        self.assertEqual((a.storage_mbs, a.storage_ms), (200, 0))


class Refused(unittest.TestCase):
    def why(self, *args):
        with self.assertRaises(SystemExit) as e:
            options.parse(list(args))
        return str(e.exception)

    def test_layout(self):
        self.assertIn("--stages: the layout is to be said", self.why("--nodes", "2"))
        self.assertIn("3 nodes for 4 shards: 4 at least",
                      self.why("--stages", "2", "--shards-per-stage", "2", "--nodes", "3"))

    def test_processes(self):
        """as many as the largest run planned, 1600 nodes and four requesters; on the host far fewer"""
        run = ("--emulate", "duo256m", "--stages", "20", "--shards-per-stage", "16", "--nodes", "1600")
        self.assertEqual(options.parse([*run, *["--prompt", "p0"] * 4]).N, 1600)
        self.assertIn("1600 nodes and 5 requesters: more than 1604 processes", self.why(*run, *["--prompt", "p0"] * 5))
        self.assertIn("more than 32", self.why("--stages", "2", "--nodes", "33"))

    def test_numbers(self):
        run = ("--stages", "2")
        for args, said in ((("--start", "x"), "--start K@T"), (("--start", "2@1"), "no such request"),
                           (("--node-mem", "-1"), "--node-mem MIB, or fits"), (("--node-mem", "nan"), "--node-mem"),
                           (("--graph-cap", "much"), "--graph-cap MIB or none"),
                           (("--set", "chunk_len=4"), "is --chunk-len"), (("--storage-ms", "-1"), "0 or more")):
            self.assertIn(said, self.why(*run, *args))


if __name__ == "__main__":
    unittest.main()
