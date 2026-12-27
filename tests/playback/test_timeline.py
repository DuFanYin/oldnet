"""playback.timeline: a run's timeline of the events its processes wrote, one output or several; what the run is of
(its scene) by its events; and --check, each node's steps against what its compute side counted.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import io
import json
import tempfile
import unittest
from pathlib import Path

import playback
from experiments import line
from playback import timeline

# what a simulator's run printed with --verbose: events, counts, and lines that are neither
PRINTED = ("""\
plan: fits a node of 40.00 MiB
     0.000 run: run version=2 source="simulator" stages=2 shards_per_stage=1 nodes=4 store=1 requests=1 tokens=2 """
           """prompt=7 chunk=8 seed=1 command="--stages 2 --P 1 --fault kill:3@8"
     0.005 node 1: start incarnation=1 logs=0 values=0
     0.005 node 1: assigned shard=1 was=-1
     0.005 node 1: stores shards=[1]
     0.008 node 1: ready shard=1
     1.000 requester 4: request requester=4 tokens=2 prompt=7
     1.200 node 1: computes requester=4 request=1
     1.300 node 1: step step=0
     2.000 node 1: through step=0
     2.000 node 1: step step=1
     4.000 requester 4: token requester=4 request=1 n=1
     5.000 simulation: after-token: node -1, shard -1, needs shard -1
     8.000 run: off node=3 shard=1
     9.000 node 1: through step=1
    26.000 requester 4: token requester=4 request=1 n=2
    26.000 requester 4: done requester=4 request=1 tokens=2
    26.100 node 1: counts steps steps=2
    26.100 run: end ok="1" nodes="4"
  node 1: shard 1, KV cache after step 1, log put through step 1, its parts through 1
simulation-result: ok=1 seed=1 nodes=4
""")


def lines_of(text):
    return line.read_all(text)


class Timeline(unittest.TestCase):
    def test_of_what_a_run_printed(self):
        run, events = timeline.timeline_of(lines_of(PRINTED))
        self.assertEqual(run, {"source": "simulator", "stages": 2, "shards_per_stage": 1, "nodes": 4, "store": 1,
                               "requests": 1, "tokens": 2, "prompt": {"tokens": 7}, "chunk": 8, "seed": 1,
                               "command": "--stages 2 --P 1 --fault kill:3@8",
                               "scene": {"name": "destroyed", "destroyed": 25, "blows": 1}})
        self.assertEqual(events[0], {"t": 0.005, "e": "start", "node": 1, "incarnation": 1, "logs": 0, "values": 0})
        self.assertEqual(events[2], {"t": 0.005, "e": "stores", "node": 1, "shards": [1]})
        self.assertEqual(events[4], {"t": 1.0, "e": "request", "requester": 4, "tokens": 2, "prompt": 7})
        self.assertEqual(events[-1], {"t": 26.1, "e": "end", "ok": "1", "nodes": "4"})
        # the experiment's off is of the node it names; the counts and the sentences are no events
        self.assertEqual([e for e in events if e["e"] == "off"], [{"t": 8.0, "e": "off", "node": 3, "shard": 1}])
        self.assertEqual(len(events), 15)

    def test_written_and_read_back(self):
        out = io.StringIO()
        playback.write(*timeline.timeline_of(lines_of(PRINTED)), out)
        first = json.loads(out.getvalue().splitlines()[0])
        self.assertEqual((first["timeline"], first["nodes"]), (2, 4))
        run, events = playback.read(out.getvalue().splitlines())
        self.assertEqual((run["scene"]["name"], len(events)), ("destroyed", 15))

    def test_not_a_runs_output(self):
        with self.assertRaisesRegex(ValueError, "no `run` event"):
            timeline.timeline_of(lines_of("     0.005 node 1: ready shard=1\n"))
        with self.assertRaisesRegex(ValueError, "version 1"):
            timeline.timeline_of(lines_of('     0.000 run: run version=1 nodes=4 prompt=7\n'))

    def test_scene(self):
        def scene(*events, most=False):
            return timeline.scene_of([{"t": t, "e": e, **k} for t, e, k in events], 8, most)

        self.assertEqual(scene((1.0, "ready", {"node": 1})), {"name": "undisturbed"})
        blows = [(5.0, "off", {"node": 1}), (5.0, "off", {"node": 2}), (9.0, "off", {"node": 3})]
        self.assertEqual(scene(*blows), {"name": "destroyed", "destroyed": 38, "blows": 2})
        self.assertEqual(scene(*blows, most=True), {"name": "destroyed", "destroyed": 38, "blows": 2, "max": True})
        for other in ((6.0, "on", {"node": 1, "wiped": 0}), (6.0, "stop", {"node": 4, "frozen": 0}),
                      (6.0, "cut", {"id": 0, "a": [1], "b": []}), (6.0, "off", {"requester": 8})):
            self.assertEqual(scene(*blows, other), {"name": "faults"})

    def test_a_run_directorys_outputs_in_the_order_of_time(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "run.log").write_text(
                "experiments.run: 1 x 2 shards, 2 nodes on this host, 1 request(s)\n" +
                line.write(0.5, "run", "run", version=2, source="processes", stages=1, shards_per_stage=2, nodes=2,
                           store=1, requests=1, tokens=1, prompt=4, chunk=8, command="--stages 1 --P 2") + "\n" +
                line.write(8.0, "run", "stop", node=0, frozen=False) + "\n" +
                line.write(9.0, "run", "end", took=7.0) + "\n")
            for n in (10, 0):
                (d / f"node{n}.log").write_text(line.write(1.0 + n, "node 0", "ready", shard=n) + "\n")
            (d / "requester0.log").write_text(line.write(2.0, "requester 2", "request", requester=2, tokens=1, prompt=4)
                                              + "\n" + line.write(8.0, "requester 2", "token", requester=2, request=1,
                                                                  n=1) + "\n")
            self.assertEqual([p.name for p in timeline.outputs(d)],
                             ["run.log", "node0.log", "node10.log", "requester0.log"])
            run, events = timeline.timeline_of(timeline.lines_of(timeline.outputs(d)))
        self.assertEqual((run["source"], run["scene"]), ("processes", {"name": "faults"}))
        # at one time: the experiment's before the others'
        self.assertEqual([(e["t"], e["e"]) for e in events],
                         [(1.0, "ready"), (2.0, "request"), (8.0, "stop"), (8.0, "token"), (9.0, "end"),
                          (11.0, "ready")])


class Check(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(timeline.steps_differ(lines_of(PRINTED)), (1, []))
        # a step its compute side counted and no event says begun
        fewer = PRINTED.replace("     2.000 node 1: step step=1\n", "")
        looked, wrong = timeline.steps_differ(lines_of(fewer))
        self.assertEqual((looked, wrong), (1, ["node 1: through 2 steps, its compute side counted 2, begun 1"]))
        # a real node's counts: decode's steps and the prompt's
        real = PRINTED.replace("counts steps steps=2", "counts steps decode_steps=1 decode_compute_ns=5 prompt_steps=1")
        self.assertEqual(timeline.steps_differ(lines_of(real)), (1, []))
        # one started again: its counts are of its last process, and it is not looked at
        again = PRINTED.replace("    26.100 node 1: counts", "    20.000 node 1: start incarnation=2 logs=1 values=3\n"
                                                             "    26.100 node 1: counts")
        self.assertEqual(timeline.steps_differ(lines_of(again)), (0, []))


if __name__ == "__main__":
    unittest.main()
