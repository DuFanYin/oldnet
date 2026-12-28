"""experiments.playback.timeline: a run's timeline of the events its processes wrote, one output or several; what the
run is of (its scene) by its events; and --check, each node's steps against what its compute side counted, and the KV
caches that went back against what the simulation's oracle counted.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import io
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from common import line
from experiments import BUILD, ROOT, playback
from experiments.playback import timeline

SMALL = "--stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 4 --shards-per-node 3 --n-gen 20"

# what a simulator's run printed with --verbose: events, counts, and lines that are neither
PRINTED = ("""\
plan: fits a node of 40.00 MiB
     0.000 run: run version=2 source="simulator" stages=2 shards_per_stage=1 nodes=4 shards_per_node=1 requests=1 """
           """tokens=2 prompt=7 chunk=8 seed=1 command="--stages 2 --shards-per-stage 1 --fault kill:3@8"
     0.005 node 1: start incarnation=1 logs=0 values=0
     0.005 node 1: assigned shard=1 was=-1
     0.005 node 1: storage shards=[1]
     0.008 node 1: ready shard=1
     1.000 requester 4: request requester=4 tokens=2 prompt=7
     1.200 node 1: request_started requester=4 request=1
     1.300 node 1: step_started step=0
     2.000 node 1: step_done step=0
     2.000 node 1: step_started step=1
     4.000 requester 4: token requester=4 request=1 n=1
     5.000 simulation: after-token: node -1, shard -1, needs shard -1
     8.000 run: off node=3 shard=1
     9.000 node 1: step_done step=1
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
        self.assertEqual(run, {"source": "simulator", "stages": 2, "shards_per_stage": 1, "nodes": 4,
                               "shards_per_node": 1, "requests": 1, "tokens": 2, "prompt": {"tokens": 7},
                               "chunk": 8, "seed": 1,
                               "command": "--stages 2 --shards-per-stage 1 --fault kill:3@8",
                               "scene": {"name": "destroyed", "destroyed": 25, "blows": 1}})
        self.assertEqual(events[0], {"t": 0.005, "e": "start", "node": 1, "incarnation": 1, "logs": 0, "values": 0})
        self.assertEqual(events[2], {"t": 0.005, "e": "storage", "node": 1, "shards": [1]})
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
                           shards_per_node=1, requests=1, tokens=1, prompt=4, chunk=8,
                           command="--stages 1 --shards-per-stage 2") + "\n" +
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
        fewer = PRINTED.replace("     2.000 node 1: step_started step=1\n", "")
        looked, wrong = timeline.steps_differ(lines_of(fewer))
        self.assertEqual((looked, wrong), (1, ["node 1: through 2 steps, its compute side counted 2, begun 1"]))
        # a real node's counts: decode's steps and the prompt's
        real = PRINTED.replace("counts steps steps=2", "counts steps decode_steps=1 decode_compute_ns=5 prompt_steps=1")
        self.assertEqual(timeline.steps_differ(lines_of(real)), (1, []))
        # one restarted: its counts are of its last process, and it is not looked at
        again = PRINTED.replace("    26.100 node 1: counts", "    20.000 node 1: start incarnation=2 logs=1 values=3\n"
                                                             "    26.100 node 1: counts")
        self.assertEqual(timeline.steps_differ(lines_of(again)), (0, []))
        # one killed after its last counts line: the steps it went through since are not held against that line
        killed = PRINTED.replace("    26.100 node 1: counts steps steps=2\n", "").replace(
            "     2.000 node 1: step_started step=1\n",
            "     2.000 node 1: step_started step=1\n     2.500 node 1: counts steps steps=1\n")
        self.assertEqual(timeline.steps_differ(lines_of(killed)), (1, []))
        # a counts line in the middle that is behind the events of its time
        behind = PRINTED.replace("    26.100 node 1: counts", "    25.000 node 1: counts steps steps=0\n"
                                                              "    26.100 node 1: counts")
        looked, wrong = timeline.steps_differ(lines_of(behind))
        self.assertEqual((looked, len(wrong)), (1, 1))

    def test_the_order_of_a_nodes_events_is_the_protocols(self):
        """EVENT_ORDER against the events that protocol/node/state.h lists in the order they are to be read"""
        header = (ROOT / "protocol" / "node" / "state.h").read_text()
        listed = header.partition("in the order it is to be read:")[2].partition("std::vector<NodeEvent>")[0]
        self.assertEqual(re.findall(r"(?m)^//   ([a-z_]+) {2,}\w", listed), list(timeline.EVENT_ORDER))
        self.assertEqual(list(timeline.EVENT_ORDER.values()), sorted(timeline.EVENT_ORDER.values()))

    def test_kv_cache_rollbacks(self):
        def rollbacks(*events):
            return timeline.count_rollbacks([line.read(line.write(t, "node 1", kind, **v)) for t, kind, v in events])

        begins = [(1.0, "start", {"incarnation": 1}), (1.0, "assigned", {"shard": 1, "was": -1}),
                  (2.0, "request_started", {"requester": 4, "request": 1}), (2.0, "step_started", {"step": 0}),
                  (3.0, "step_done", {"step": 0}), (3.0, "step_started", {"step": 1}), (4.0, "step_done", {"step": 1})]
        dropped = (5.0, "dropped", {"cache": 1})
        self.assertEqual(rollbacks(*begins), (0, []))
        # by nothing of its own: at the same time it says it moved, but by an input after
        self.assertEqual(rollbacks(*begins, dropped), (1, ["node 1 at 5.000 s let go of its KV cache of step 1"]))
        self.assertEqual(rollbacks(*begins, dropped, (5.0, "assigned", {"shard": 2, "was": 1}))[0], 1)
        self.assertEqual(len(rollbacks(*begins, dropped, (5.0, "assigned", {"shard": 2, "was": 1}))[1]), 1)
        # it moved; its compute side lost it, which excuses one
        self.assertEqual(rollbacks(*begins, (5.0, "assigned", {"shard": 2, "was": 1}), dropped), (1, []))
        lost = (4.9, "kv_cache_lost", {"run": 1})
        self.assertEqual(rollbacks(*begins, lost, dropped), (1, []))
        again = [(6.0, "step_done", {"step": 0}), (7.0, "dropped", {"cache": 0})]
        count_and_others = rollbacks(*begins, lost, dropped, *again)
        self.assertEqual([len(x) if isinstance(x, list) else x for x in count_and_others], [2, 1])
        # an empty one, one as far at once, another request, another process: none went back
        self.assertEqual(rollbacks(*begins[:4], (5.0, "dropped", {"cache": -1})), (0, []))
        self.assertEqual(rollbacks(*begins, dropped, (5.0, "step_done", {"step": 1})), (0, []))
        self.assertEqual(rollbacks(*begins, (5.0, "request_started", {"requester": 5, "request": 1})), (0, []))
        self.assertEqual(rollbacks(*begins, (5.0, "start", {"incarnation": 2})), (0, []))

    def test_kv_cache_rollbacks_as_the_oracle_counts_them(self):
        for args, least in (("--fault kill:4,13@10", 1),    # a shard lost: the node that goes there drops its own
                            ("--fault wipe:4@10-11 --fault kill:3,12,21@14", 1),
                            ("--requests 2 --every 3 --fault stop:r0@8-20 --fault kill:5,14@12", 1), ("", 0)):
            with self.subTest(args), tempfile.TemporaryDirectory() as d:
                events = Path(d) / "run.events"
                r = subprocess.run([BUILD / "simulate", *SMALL.split(), *args.split(), "--events", events],
                                   capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
                lines = timeline.lines_of([events])
                count, wrong = timeline.rollbacks_differ(lines)
                self.assertEqual((wrong, timeline.steps_differ(lines)[1]), ([], []))
                self.assertGreaterEqual(count, least)
                self.assertIn("taken_back", next(x for x in lines if x.kind == "end").values)


if __name__ == "__main__":
    unittest.main()
