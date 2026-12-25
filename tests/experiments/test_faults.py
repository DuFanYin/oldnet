"""A run's faults (experiments/run/faults.py): what --fault says, the router's lines for a cut
(emulator/network.py), and the recomputations held against the faults before them.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import unittest

from emulator import network
from experiments.run import cli, faults
from experiments.run.measure import let_go_in
from experiments.run.report import let_go


class Parse(unittest.TestCase):
    def test_of_nodes(self):
        events, cuts = faults.parse(["kill:0-1,5@2", "stop:3@1-4"], 8)
        self.assertEqual(events, [(1.0, "stop", 3), (2.0, "kill", 0), (2.0, "kill", 1), (2.0, "kill", 5),
                                  (4.0, "cont", 3)])
        self.assertEqual(cuts, [])

    def test_started_again(self):
        """at once, or a while after it was killed"""
        self.assertEqual(faults.parse(["restart:1@2", "wipe:3@4"], 8)[0], [(2.0, "restart", 1), (4.0, "wipe", 3)])
        self.assertEqual(faults.parse(["restart:1@2-5", "wipe:3@4-9.5"], 8)[0],
                         [(2.0, "kill", 1), (4.0, "kill", 3), (5.0, "restart", 1), (9.5, "wipe", 3)])

    def test_cuts(self):
        """the two sides, the rest when only one is given, the requesters among them; for good with no end"""
        events, cuts = faults.parse(["cut:1,5@2-12", "oneway:0-1|3,r@3-4", "cut:r1|0@5"], 6, requests=2)
        self.assertEqual(events, [(2.0, "cut", 0), (3.0, "oneway", 1), (4.0, "heal", 1), (5.0, "cut", 2),
                                  (12.0, "heal", 0)])
        self.assertEqual(cuts, [((1, 5), (0, 2, 3, 4, 6, 7), False, "1,5"), ((0, 1), (3, 6, 7), True, "0-1|3,r"),
                                ((7,), (0,), False, "r1|0")])

    def test_refused(self):
        for bad in ("kill:@2", "kill:x@2", "nap:1@2", "kill:9@1", "kill:1@2-3", "stop:1@2", "stop:1@3-2",
                    "restart:1@3-3", "cut:@2", "cut:8@2", "cut:1|1-2@2", "cut:0-6@2", "oneway:1@2-3", "cut:r1@2",
                    "kill:r@2"):
            with self.assertRaises(ValueError, msg=bad):
                faults.parse([bad], 6)

    def test_options(self):
        """cuts are the emulator's: a run on the host refuses them"""
        args = ["--stages", "2", "--P", "2", "--fault", "cut:1@2-3"]
        with self.assertRaises(SystemExit):
            cli.options(args, checking=False)
        a = cli.options([*args, "--emulate", "host"], checking=False)
        self.assertEqual((len(a.faults), a.cuts[0].b), (2, (0, 2, 3, 4, 5)))      # five nodes and a requester

    def test_line(self):
        cuts = faults.parse(["cut:1,5@2-12"], 6)[1]
        self.assertEqual(faults.line("kill", [1, 2, 3], cuts, 2.04, 9.1234),
                         "  at 2.0 s (9.123 s in the logs): kill nodes 1-3")
        self.assertEqual(faults.line("heal", [0], cuts, 12, 19.1), "  at 12.0 s (19.100 s in the logs): heal 1,5")


class Judged(unittest.TestCase):
    """each recomputation with the last fault before it, as the simulation's oracle counts them"""
    LINES = ["  every node ready after 4.0 s", "  at 2.0 s (6.0 s in the logs): kill nodes 1,5",
             "  at 12.0 s (16.000 s in the logs): heal 1,5"]

    @staticmethod
    def attempt(t, k, node=8, start=2):
        return f"    {t:.3f} node {node}: request 9/1: shard 1 stalled: attempt {k} from {start}\n"

    def judge(self, *logs, lines=LINES):
        rs = faults.recomputations(dict(enumerate(logs)), faults.happened(lines))
        return [(r.attempt, r.fault, r.nth) for r in rs], faults.judged(rs)

    def test_happened(self):
        """the lines of the run, those before the logs' time had three places too"""
        self.assertEqual(faults.happened(self.LINES), [(6.0, "kill nodes 1,5"), (16.0, "heal 1,5")])

    def test_once(self):
        rs, (lines, ok) = self.judge(self.attempt(12, 1) + self.attempt(20, 2))
        self.assertEqual(rs, [(1, (6.0, "kill nodes 1,5"), 1), (2, (16.0, "heal 1,5"), 1)])
        self.assertTrue(ok)
        self.assertIn("each the first of its request since a fault", lines[0])

    def test_twice(self):
        rs, (lines, ok) = self.judge(self.attempt(12, 1) + self.attempt(14, 2))
        self.assertEqual([n for _, _, n in rs], [1, 2])
        self.assertFalse(ok)
        self.assertIn("1 NOT the first", lines[0])

    def test_no_fault(self):
        self.assertFalse(self.judge(self.attempt(12, 1), lines=[])[1][1])
        self.assertEqual(self.judge("", lines=[])[1], (["  recomputations by the fault before them: none"], True))

    def test_taken_as_absent(self):
        """a node the coordinator takes as absent is a fault from when it took it so, while it does; one another node
        takes so is none"""
        absent = "    14.000 node 8: takes node 3 as absent, for 0.500 s now\n"
        twice = self.attempt(12, 1) + self.attempt(14.2, 2)
        self.assertEqual(self.judge(twice + absent)[0][1], (2, (13.5, "node 8 takes node 3 as absent"), 1))
        self.assertFalse(self.judge(twice + absent + "    14.100 node 8: hears node 3 again\n")[1][1])
        self.assertFalse(self.judge(twice, absent.replace("node 8", "node 7"))[1][1])

    def test_two_coordinators(self):
        """the later's taking the role over, while both hold it; an attempt both begin is one"""
        role = "    {} node {}: takes the coordinator's role over\n"
        both = role.format("1.000", 8) + self.attempt(12, 1)
        later = role.format("13.000", 7) + self.attempt(13.5, 1, node=7) + self.attempt(14, 2, node=7)
        self.assertEqual(self.judge(both, later)[0], [(1, (6.0, "kill nodes 1,5"), 1),
                                                      (2, (13.0, "node 7 takes the coordinator's role over"), 1)])
        self.assertFalse(self.judge(both + "    13.100 node 8: steps down for 7\n", later)[1][1])


class LetGo(unittest.TestCase):
    def test_line(self):
        self.assertEqual(let_go({"after": 1.25, "nodes": 9, "held": []}),
                         (True, "  held of the requests 1.2 s after the last was done: nothing, by the 9 nodes asked"))
        ok, line = let_go({"after": 12.0, "nodes": 9, "held": [[3, 1, 1, 4]]})
        self.assertFalse(ok)
        self.assertIn("node 3: 1 lanes not told, 1 KV caches, 4 checkpoints", line)

    def test_in(self):
        self.assertEqual(let_go_in("numbers: failure_timeout_ms 4000, of 100 to 100 (...)\nnumbers:   so ...\n"
                                   "numbers: poll_ms 1000, of 25 to 1988; ...\n"), 12.0)
        self.assertIsNone(let_go_in("splits: none\n"))


class Router(unittest.TestCase):
    """the router's lines: a table a way, with a black hole for each node sent to and a rule for each that sends"""
    NODES = [{"id": i, "ns": f"n{i}"} for i in range(4)]

    def test_lines(self):
        net = {"nodes": self.NODES, **network.build(self.NODES)}
        begin, end = network.cut_lines(net, 3, (0, 1), (2,), oneway=True)
        self.assertEqual(begin, [f"route add blackhole {self.NODES[2]['ip']}/32 table 1006",
                                 "rule add pref 1006 iif n0 lookup 1006", "rule add pref 1006 iif n1 lookup 1006"])
        self.assertEqual(end, ["rule del pref 1006 iif n0 lookup 1006", "rule del pref 1006 iif n1 lookup 1006",
                               "route flush table 1006"])
        both, _ = network.cut_lines(net, 3, (0, 1), (2,), oneway=False)
        self.assertEqual(both[:3], begin)
        self.assertEqual(both[3:], [f"route add blackhole {self.NODES[0]['ip']}/32 table 1007",
                                    f"route add blackhole {self.NODES[1]['ip']}/32 table 1007",
                                    "rule add pref 1007 iif n2 lookup 1007"])


if __name__ == "__main__":
    unittest.main()
