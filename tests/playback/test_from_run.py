"""playback.from_run: a real run's directory becomes its timeline: the nodes' lines the same events as a simulator
run's, what the run did to the nodes, the requester's tokens; and --check finds an event the timeline lacks."""
import json
import tempfile
import unittest
from pathlib import Path

import playback
from playback import from_run, protocol_lines

COUNTS = ("   {t:.3f} node {n}: counts protocol admissions={a} moves={m} take_overs={o} datagrams_in=5\n")
COUNTS = ("   {t:.3f} node {n}: counts protocol moves={m} datagrams_in=5\n")
LOGS = {    # node 3 is killed; node 1 is started again and counts from nothing; node 2 goes to node 3's shard
    0: "   0.008 node 0: ready on shard 0\n" + COUNTS.format(t=10, n=0, a=0, m=0, o=0) +
       COUNTS.format(t=31, n=0, a=0, m=0, o=0),
    0: "   0.008 node 0: ready on shard 0\n" + COUNTS.format(t=10, n=0, m=0) +
       COUNTS.format(t=31, n=0, m=0),
    1: "   0.005 node 1: ready on shard 1\n" +
       COUNTS.format(t=5, n=1, a=0, m=3, o=0) +
       "   12.500 node 1: ready on shard 1\n" + COUNTS.format(t=31, n=1, a=0, m=0, o=0),
       COUNTS.format(t=5, n=1, m=3) +
       "   12.500 node 1: ready on shard 1\n" + COUNTS.format(t=31, n=1, m=0),
    2: "   0.019 node 2: ready on shard 0\n   14.157 node 2: assigned shard 1 (was 0)\n   20.500 node 2: ready on "
       "shard 1\nrepack: a line of llama.cpp's\n" + COUNTS.format(t=31, n=2, a=0, m=1, o=0),
       "shard 1\nrepack: a line of llama.cpp's\n" + COUNTS.format(t=31, n=2, m=1),
    3: "   0.020 node 3: ready on shard 1\n",
    4: "   1.135 node 4: takes the coordinator's role over\n   2.091 node 4: request 5/1 into lane 0 (epoch 1)\n"
       COUNTS.format(t=31, n=4, a=1, m=0, o=1),
    4: "   22.000 node 4: something else, 12 of it\n" +
       COUNTS.format(t=31, n=4, m=0),
}
SEEN = {"argv": ["--stages", "2", "--P", "1", "--nodes", "5", "--n-gen", "2", "--fault", "kill:3@6", "--fault",
                 "restart:1@8", "--fault", "stop:0@9-10"],
        "events": ["  every node ready after 0.4 s",
                   "  the requesters start at 2.000 s in the logs (the times below are since then)",
                   "  at 6.0 s (8.000 s in the logs): kill node 3", "  at 8.0 s (10.000 s in the logs): restart node 1",
                   "  at 9.0 s (11.000 s in the logs): stop node 0", "  at 10.0 s (12.000 s in the logs): cont node 0"],
        "took": 26.5, "left": {"after": 5.0, "nodes": 4, "held": []}}


class FromRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        for n, log in LOGS.items():
            (self.d / f"node{n}.log").write_text(log)
        (self.d / "seen.json").write_text(json.dumps(SEEN))
        (self.d / "prompt0.txt").write_text("7 8 9\n")
        (self.d / "reference0.txt").write_text("1 2\n")
        (self.d / "requester0.out").write_text("tokens 1 2\nms 4000.0 26000.0\n")
        self.run_, self.events, self.left = from_run.timeline_of(self.d)

    def test_its_events_in_the_order_of_their_times(self):
        self.assertEqual([e["e"] for e in self.events], ["ready"] * 4 + [
            "coordinator", "request", "admitted", "token", "off", "off", "on", "ready", "assigned", "ready",
            "request", "token", "off", "off", "on", "ready", "assigned", "ready",
            "token", "done", "end"])
        self.assertTrue(all(a["t"] <= b["t"] for a, b in zip(self.events, self.events[1:], strict=False)))
        self.assertIn({"t": 10.0, "e": "on", "node": 1, "wiped": False}, self.events)
        self.assertIn({"t": 2.0, "e": "request", "requester": 5, "request": 1}, self.events)
        self.assertIn({"t": 6.0, "e": "token", "n": 1}, self.events)
        self.assertEqual(self.events[-1], {"t": 28.5, "e": "end", "result": {
            "nodes": 5, "requests": 1, "done": 1, "tokens": 2, "alive": 4}})
        self.assertEqual(self.left, {"node N: something else, N of it": 1, "the run's: stop": 1, "the run's: cont": 1})

    def test_the_run(self):
        self.assertEqual({k: v for k, v in self.run_.items() if k != "command"}, {
            "source": "processes", "stages": 2, "shards_per_stage": 1, "nodes": 5, "tokens": 2,
            "scene": {"name": "faults"}, "prompt": {"tokens": 3}})
        self.assertEqual(playback.fold(self.run_, self.events)["alive"], 4)

    def test_check(self):
        """a node's own counts, of its last process, against the timeline's events of it; one lost is found"""
        rows = from_run.differences(self.d, self.run_, self.events)
        self.assertEqual([r for r in rows if r[1] != r[2]], [])
        self.assertIn(("moves", 1, 1), rows)
        lost = [e for e in self.events if e["e"] != "assigned"]
        self.assertIn(("moves", 0, 1), from_run.differences(self.d, self.run_, lost))


class Lines(unittest.TestCase):
    def test_a_line_that_is_no_event_is_counted_by_its_kind(self):
        self.assertIsNone(protocol_lines.event_of(1.0, "node 3: loaded shard 4 in 2.0 s"))
        self.assertEqual(protocol_lines.kind_of("node 3: log 0_1 (64 bytes, 00ab00cd00ef0012) written"),
                         "node N: log N_N (N bytes, N) written")


if __name__ == "__main__":
    unittest.main()
