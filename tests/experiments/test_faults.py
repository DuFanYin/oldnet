"""A run's faults (experiments/run/faults.py): what --fault says, the events the run says as they happen
(experiments/run/run.py, Run.happen), and the router's lines for a cut (emulator/cluster/network.py).

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from common.record import ExperimentRecord
from emulator.cluster import network
from experiments.run import faults, options
from experiments.run.budget import logged_of, release_timeout_s
from experiments.run.report import describe_release
from experiments.run.run import Run


class Parse(unittest.TestCase):
    def test_of_nodes(self):
        events, cuts = faults.parse(["kill:0-1,5@2", "stop:3@1-4"], 8)
        self.assertEqual(
            events, [(1.0, "stop", 3), (2.0, "kill", 0), (2.0, "kill", 1), (2.0, "kill", 5), (4.0, "cont", 3)]
        )
        self.assertEqual(cuts, [])

    def test_restarted(self):
        """at once, or a while after it was killed"""
        self.assertEqual(faults.parse(["restart:1@2", "wipe:3@4"], 8)[0], [(2.0, "restart", 1), (4.0, "wipe", 3)])
        self.assertEqual(
            faults.parse(["restart:1@2-5", "wipe:3@4-9.5"], 8)[0],
            [(2.0, "kill", 1), (4.0, "kill", 3), (5.0, "restart", 1), (9.5, "wipe", 3)],
        )

    def test_cuts(self):
        """the two sides, the rest when only one is given, the requesters among them; for good with no end"""
        events, cuts = faults.parse(["cut:1,5@2-12", "oneway:0-1|3,r@3-4", "cut:r1|0@5"], 6, requests=2)
        self.assertEqual(
            events, [(2.0, "cut", 0), (3.0, "oneway", 1), (4.0, "heal", 1), (5.0, "cut", 2), (12.0, "heal", 0)]
        )
        self.assertEqual(
            cuts,
            [
                ((1, 5), (0, 2, 3, 4, 6, 7), False, "1,5"),
                ((0, 1), (3, 6, 7), True, "0-1|3,r"),
                ((7,), (0,), False, "r1|0"),
            ],
        )

    def test_refused(self):
        for bad in (
            "kill:@2",
            "kill:x@2",
            "nap:1@2",
            "kill:9@1",
            "kill:1@2-3",
            "stop:1@2",
            "stop:1@3-2",
            "restart:1@3-3",
            "cut:@2",
            "cut:8@2",
            "cut:1|1-2@2",
            "cut:0-6@2",
            "oneway:1@2-3",
            "cut:r1@2",
            "kill:r@2",
        ):
            with self.assertRaises(ValueError, msg=bad):
                faults.parse([bad], 6)

    def test_options(self):
        """cuts are the emulator's: a run on the host refuses them"""
        args = ["--stages", "2", "--shards-per-stage", "2", "--fault", "cut:1@2-3"]
        with self.assertRaises(SystemExit):
            options.parse(args)
        o = options.parse([*args, "--emulate", "host"])
        self.assertEqual((len(o.faults), o.cuts[0].b), (2, (0, 2, 3, 4)))  # four nodes and a requester

    def test_describe_events(self):
        cuts = faults.parse(["cut:1,5@2-12"], 6)[1]
        self.assertEqual(
            faults.describe_events("kill", [1, 2, 3], cuts, 2.04, 9.1234),
            "  at 2.0 s (9.123 s in the logs): kill nodes 1-3",
        )
        self.assertEqual(
            faults.describe_events("heal", [0], cuts, 12, 19.1), "  at 12.0 s (19.100 s in the logs): heal 1,5"
        )


class Happen(unittest.TestCase):
    """what the run does to a process and says of it, an event each: the processes are made up"""

    class Process:
        def __init__(self, pid):
            self.pid, self.gone, self.got, self.waited = pid, False, [], False

        def poll(self):
            return 0 if self.gone else None

        def send_signal(self, sig):
            self.got.append(sig)
            self.gone = self.gone or sig == signal.SIGKILL

        def wait(self):
            self.waited = True

    def test_events(self):
        o = options.parse(["--emulate", "host", "--stages", "6", "--fault", "cut:1,5@2-12", "--fault", "oneway:0|3@3"])
        cut, pids = [], iter([*range(100, 106), 203, 202])  # node 3's, then node 2's
        launcher = SimpleNamespace(
            cut=lambda no, c, begins: cut.append((no, begins)), popen=lambda *_: self.Process(next(pids))
        )
        with tempfile.TemporaryDirectory() as d:
            rec = ExperimentRecord(d, "run.log")
            r = Run(o, Path(d), launcher, Path(d) / "plan.txt", 0, rec)
            for i in range(o.N):
                r.start_node(i)
            first = dict(r.nodes)
            for what, which in (
                ("kill", 2),
                ("restart", 3),
                ("wipe", 2),
                ("stop", 4),
                ("cont", 4),
                ("cut", 0),
                ("oneway", 1),
                ("heal", 0),
            ):
                r.happen(what, which)
            self.assertTrue((Path(d) / "n2" / "emptied").exists() and not (Path(d) / "n3").exists())
        rec.close()
        said = [(x.pop("e"), {k: v for k, v in x.items() if k != "t"}) for x in r.events]
        self.assertEqual(
            said,
            [
                ("off", {"node": 2}),
                ("off", {"node": 3}),
                ("on", {"node": 3, "wiped": 0}),  # it ran: it ends first
                ("on", {"node": 2, "wiped": 1}),  # it was gone
                ("stop", {"node": 4, "frozen": 0}),
                ("cont", {"node": 4}),
                ("cut", {"id": 0, "a": [1, 5], "b": [0, 2, 3, 4, 6], "oneway": 0, "for_good": 0}),
                ("cut", {"id": 1, "a": [0], "b": [3], "oneway": 1, "for_good": 1}),
                ("heal", {"id": 0}),
            ],
        )
        self.assertEqual(cut, [(0, True), (1, True), (0, False)])
        self.assertEqual(r.nodes[4].got, [signal.SIGSTOP, signal.SIGCONT])
        self.assertEqual((r.nodes[2].pid, r.nodes[3].pid, r.killed), (202, 203, {102, 103}))
        # one killed for good is not waited for; one restarted is gone before the next starts
        self.assertEqual((first[2].waited, first[3].waited), (False, True))


class Release(unittest.TestCase):
    def test_line(self):
        self.assertEqual(
            describe_release({"after": 1.25, "nodes": 9, "held": []}),
            "  held of the requests 1.2 s after the last was done: nothing, by the 9 nodes asked",
        )
        line = describe_release({"after": 12.0, "nodes": 9, "held": [[3, 1, 1]]})
        self.assertIn("it is to be NOTHING: node 3: 1 requests not told done, 1 KV caches", line)

    def test_in(self):
        """of a budget's text the line of its figures alone is read; a budget without one is no budget"""
        budget = (
            "numbers: failure_timeout_ms 5000, of 100 to 100 (...)\n"
            "numbers: refresh_interval_ms 2000, of 25 to 1988\n"
            "figures: F_ms 4000 F_least_ms 3211 T_ms 1000 T_least_ms 73 logs_token_bytes 1572864\nsplits: none\n"
        )
        self.assertEqual(release_timeout_s(budget), 12.0)
        self.assertEqual(logged_of(budget), 1.5)
        with self.assertRaises(ValueError):
            release_timeout_s("splits: none\n")


class Router(unittest.TestCase):
    """the router's lines: a table a way, with a black hole for each node sent to and a rule for each that sends"""

    def test_lines(self):
        net = SimpleNamespace(nodes=[link.node for link in network.build(4)])
        begin, end = network.cut_lines(net, 3, (0, 1), (2,), oneway=True)
        self.assertEqual(
            begin,
            [
                f"route add blackhole {net.nodes[2].ip}/32 table 1006",
                "rule add pref 1006 iif n0 lookup 1006",
                "rule add pref 1006 iif n1 lookup 1006",
            ],
        )
        self.assertEqual(
            end,
            [
                "rule del pref 1006 iif n0 lookup 1006",
                "rule del pref 1006 iif n1 lookup 1006",
                "route flush table 1006",
            ],
        )
        both, _ = network.cut_lines(net, 3, (0, 1), (2,), oneway=False)
        self.assertEqual(both[:3], begin)
        self.assertEqual(
            both[3:],
            [
                f"route add blackhole {net.nodes[0].ip}/32 table 1007",
                f"route add blackhole {net.nodes[1].ip}/32 table 1007",
                "rule add pref 1007 iif n2 lookup 1007",
            ],
        )


if __name__ == "__main__":
    unittest.main()
