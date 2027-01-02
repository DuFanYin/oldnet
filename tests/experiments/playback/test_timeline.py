"""experiments.playback.timeline: a run's timeline of the events its processes wrote, one output or several; what the
run is of (its scene) by its events; and its recoveries, as experiments.record.recoveries tells them.
experiments.playback.site: the page's directory made of runs' outputs, and made again of others.
experiments.playback.serve: the page served with a directory's runs, as they are there and as they come.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import contextlib
import gzip
import io
import json
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from common import line
from experiments import ROOT, playback, record
from experiments.playback import serve, timeline
from experiments.playback.request_text import asked

# what a simulator's run printed with --verbose: events, counts, and lines that are neither
PRINTED = (
    """\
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
    26.100 node 1: counts steps decode_steps=1 decode_tokens=1 prompt_steps=1 prompt_tokens=7
    26.100 run: end ok="1" nodes="4"
  node 1: shard 1, KV cache after step 1, log put through step 1, its parts through 1
simulation-result: ok=1 seed=1 nodes=4
"""
)


def lines_of(text):
    return line.read_all(text)


class Timeline(unittest.TestCase):
    def test_of_what_a_run_printed(self):
        run, events = timeline.timeline_of(lines_of(PRINTED))
        self.assertEqual(
            run,
            {
                "source": "simulator",
                "stages": 2,
                "shards_per_stage": 1,
                "nodes": 4,
                "shards_per_node": 1,
                "requests": 1,
                "tokens": 2,
                "prompt": {"tokens": 7},
                "chunk": 8,
                "seed": 1,
                "command": "--stages 2 --shards-per-stage 1 --fault kill:3@8",
                "allreduces": {"handoff": 254, "head": 255},
                "scene": {"name": "destroyed", "destroyed": 25, "blows": 1},
                "recoveries": [],
                "stalls": [],
            },
        )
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

    def test_a_prompt_in_the_chat_format_reads_as_what_was_asked(self):
        chat = "<|im_start|>user\nWhy keep spares?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.assertEqual(asked(chat), "Why keep spares?")
        self.assertEqual(
            asked("<|im_start|>user\none<|im_end|>\n<|im_start|>user\ntwo\nlines<|im_end|>\n"), "two\nlines"
        )
        self.assertEqual(asked("In a small village by the sea"), "In a small village by the sea")

    def test_not_a_runs_output(self):
        with self.assertRaisesRegex(ValueError, "no `run` event"):
            timeline.timeline_of(lines_of("     0.005 node 1: ready shard=1\n"))
        with self.assertRaisesRegex(ValueError, "version 1"):
            timeline.timeline_of(lines_of("     0.000 run: run version=1 nodes=4 prompt=7\n"))

    def test_scene(self):
        def scene(*events):
            return timeline.scene_of([{"t": t, "e": e, **k} for t, e, k in events], 8)

        self.assertEqual(scene((1.0, "ready", {"node": 1})), {"name": "undisturbed"})
        blows = [(5.0, "off", {"node": 1}), (5.0, "off", {"node": 2}), (9.0, "off", {"node": 3})]
        self.assertEqual(scene(*blows), {"name": "destroyed", "destroyed": 38, "blows": 2})
        # processes killed at once end within a moment of each other: one blow
        at_once = [
            (5.0, "off", {"node": 1}),
            (5.2, "off", {"node": 2}),
            (5.4, "off", {"node": 3}),
            (5.6, "off", {"node": 4}),
        ]
        self.assertEqual(scene(*at_once), {"name": "destroyed", "destroyed": 50, "blows": 2})
        self.assertEqual(scene(*at_once[:3]), {"name": "destroyed", "destroyed": 38, "blows": 1})
        # anything else done to it, each kind by its name, in the order the page lists them
        for other, fault in (
            ((6.0, "on", {"node": 1, "wiped": 0}), "restart"),
            ((6.0, "on", {"node": 1, "wiped": 1}), "wipe"),
            ((6.0, "stop", {"node": 4, "frozen": 0}), "stop"),
            ((6.0, "stop", {"node": 4, "frozen": 1}), "freeze"),
            ((6.0, "cut", {"id": 0, "a": [1], "b": []}), "cut"),
            ((6.0, "cut", {"id": 0, "a": [1], "b": [2], "oneway": 1}), "oneway"),
            ((6.0, "unreadable", {"node": 2}), "unread"),
            ((6.0, "hang", {"node": 2}), "hang"),
            ((6.0, "off", {"requester": 8}), "requester"),
        ):
            self.assertEqual(scene(*blows, other), {"name": "faults", "faults": [fault]})
        several = [
            (6.0, "cut", {"id": 0, "a": [1], "b": []}),
            (7.0, "heal", {"id": 0}),
            (8.0, "on", {"node": 1, "wiped": 0}),
        ]
        self.assertEqual(scene(*blows, *several), {"name": "faults", "faults": ["restart", "cut"]})

    def test_a_run_directorys_outputs_in_the_order_of_time(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "run.log").write_text(
                "experiments.run: 1 x 2 shards, 2 nodes on this host, 1 request(s)\n"
                + line.write(
                    0.5,
                    "run",
                    "run",
                    version=2,
                    source="processes",
                    stages=1,
                    shards_per_stage=2,
                    nodes=2,
                    shards_per_node=1,
                    requests=1,
                    tokens=1,
                    prompt=4,
                    chunk=8,
                    command="--stages 1 --shards-per-stage 2",
                )
                + "\n"
                + line.write(8.0, "run", "stop", node=0, frozen=False)
                + "\n"
                + line.write(9.0, "run", "end", took=7.0)
                + "\n"
            )
            for n in (10, 0):
                (d / f"node{n}.log").write_text(line.write(1.0 + n, "node 0", "ready", shard=n) + "\n")
            (d / "requester0.log").write_text(
                line.write(2.0, "requester 2", "request", requester=2, tokens=1, prompt=4)
                + "\n"
                + line.write(8.0, "requester 2", "token", requester=2, request=1, n=1)
                + "\n"
            )
            self.assertEqual(
                [p.name for p in record.outputs(d)], ["run.log", "node0.log", "node10.log", "requester0.log"]
            )
            run, events = timeline.timeline_of(record.read(d).lines)
        self.assertEqual((run["source"], run["scene"]), ("processes", {"name": "faults", "faults": ["stop"]}))
        # at one time: the experiment's before the others'
        self.assertEqual(
            [(e["t"], e["e"]) for e in events],
            [(1.0, "ready"), (2.0, "request"), (8.0, "stop"), (8.0, "token"), (9.0, "end"), (11.0, "ready")],
        )


class Site(unittest.TestCase):
    def make(self, *args):
        command = [sys.executable, "-m", "experiments.playback.site", *map(str, args)]
        return subprocess.run(command, capture_output=True, text=True, cwd=ROOT)

    def test_the_runs_of_a_page_replaced_by_others(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name in ("a.events", "b.events"):
                (d / name).write_text(PRINTED)
            said = {"tokens": 7, "text": "What?", "answer": ["one", "two", "three"]}
            (d / "said.json").write_text(json.dumps(said))
            (d / "other.json").write_text(json.dumps({**said, "tokens": 8}))
            texts = ("--said", d / "other.json", d / "said.json")
            made = self.make(d / "page", d / "a.events", "--version", "c0de", *texts)
            self.assertEqual(made.returncode, 0, made.stderr)
            made = self.make(d / "page", d / "b.events", d / "page" / "runs" / "a.timeline.gz")
            self.assertEqual(made.returncode, 0, made.stderr)
            self.assertEqual({p.name for p in d.iterdir() if p.is_dir()}, {"page"})
            for f in playback.PAGE.iterdir():
                self.assertEqual((d / "page" / f.name).read_bytes(), f.read_bytes())
            runs = json.loads((d / "page" / "runs.json").read_text())["runs"]
            self.assertEqual([run["file"] for run in runs], ["runs/b.timeline.gz", "runs/a.timeline.gz"])
            self.assertEqual([run["prompt"] for run in runs], [{"tokens": 7}, {"tokens": 7}])
            first = [json.loads(gzip.open(d / "page" / run["file"], "rt").readline()) for run in runs]
            self.assertEqual(first[0]["prompt"], {"tokens": 7})
            self.assertEqual((first[1]["prompt"]["answer"], first[1]["version"]), (["one", "two"], "c0de"))

    def test_what_it_leaves_alone(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.events").write_text(PRINTED)
            (d / "work").mkdir()
            (d / "work" / "notes").write_text("kept")
            self.assertIn("no runs.json", self.make(d / "work", d / "a.events").stderr)
            self.assertEqual((d / "work" / "notes").read_text(), "kept")
            self.assertIn("several runs of one name", self.make(d / "page", d / "a.events", d / "a.events").stderr)
            self.assertFalse((d / "page").exists())


class Serve(unittest.TestCase):
    def test_the_runs_of_a_directory_as_they_are_and_as_they_come(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()) as said:
            d = Path(d)
            (d / "a.events").write_text(PRINTED)
            (d / "none.events").write_text("     0.005 node 1: ready shard=1\n")  # no run: left out, and said
            (d / "notes.txt").write_text("not a run's output")
            service = serve.Service(("127.0.0.1", 0), serve.Runs(d, [], None))
            threading.Thread(target=service.serve_forever, daemon=True).start()

            def get(path):
                with urllib.request.urlopen(f"http://127.0.0.1:{service.server_address[1]}{path}") as answer:
                    return answer.read()

            try:
                runs = json.loads(get("/runs.json"))["runs"]
                self.assertEqual([run["file"] for run in runs], ["runs/a.timeline.gz"])
                self.assertEqual((runs[0]["nodes"], runs[0]["prompt"]), (4, {"tokens": 7}))
                run, events = playback.read(gzip.decompress(get("/runs/a.timeline.gz")).decode().splitlines())
                self.assertEqual((run["source"], events[-1]["e"]), ("simulator", "end"))
                for page in ("/", "/index.html"):
                    self.assertEqual(get(page), (playback.PAGE / "index.html").read_bytes())
                self.assertEqual(get("/main.js"), (playback.PAGE / "main.js").read_bytes())
                self.assertIn("none.events: no `run` event", said.getvalue())

                (d / "b.events").write_text(PRINTED)  # a run that comes while the service is up
                (d / "runtime" / "c").mkdir(parents=True)  # a real run's directory, of one log
                (d / "runtime" / "c" / "node0.log").write_text(PRINTED)
                files = [run["file"] for run in json.loads(get("/runs.json"))["runs"]]
                self.assertEqual(files, ["runs/a.timeline.gz", "runs/b.timeline.gz", "runs/c.timeline.gz"])
                # each output's timeline is made once: a's and the one that is no run are not tried again
                self.assertEqual(said.getvalue().count("the timeline of"), 4)

                for path in ("/runs/none.timeline.gz", "/runs/../a.events", "/runs/a.timeline.gz.new", "/notes.txt"):
                    with self.assertRaises(urllib.error.HTTPError, msg=path):
                        get(path)
            finally:
                service.shutdown()
                service.server_close()


class Recoveries(unittest.TestCase):
    def test_the_first_line_has_each_recoverys_parts(self):
        """of the run that the page's own test folds (tests/experiments/playback/page_test.js)"""
        from tests.experiments.record import test_recoveries as of

        whole = of.RUN + of.up() + of.asked() + of.taken() + of.BEFORE + of.BLOW + of.COMES
        text = "\n".join(line.write(time, who, kind, **values) for time, who, kind, values in whole)
        run, _ = timeline.timeline_of(record.in_time(line.read_all(text)))
        self.assertEqual(run["recoveries"], [[[4.5, 0], [5.5, 1], [8.0, 2], [8.4, -1]]])
        # its stalls, one after another from where it began: [since, until, the longest the run's bound lets it be]
        stalls = run["stalls"][0]
        self.assertEqual((len(run["stalls"]), stalls[0][0]), (1, 4.5))
        self.assertTrue(all(len(stall) == 3 and stall[1] is not None for stall in stalls), stalls)
        self.assertEqual([a[1] for a in stalls[:-1]], [b[0] for b in stalls[1:]])
        text = "\n".join(
            line.write(time, who, kind, **values) for time, who, kind, values in whole[: -len(of.COMES) + 1]
        )  # one that did not end
        run, _ = timeline.timeline_of(record.in_time(line.read_all(text)))
        self.assertEqual(run["recoveries"], [[[4.5, 0], [5.5, 1]]])
        self.assertIsNone(run["stalls"][0][-1][1])  # it stands when the record ends


if __name__ == "__main__":
    unittest.main()
