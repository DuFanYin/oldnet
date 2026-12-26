"""playback.from_simulator and playback.made_up: a run's printed lines become its timeline's events, the timeline
folds to the run's own summary, and a made-up timeline is one the page can read."""
import io
import unittest

import playback
from playback import from_simulator, made_up, pack, said

PRINTED = """\
     0.005 node 1: ready on shard 1
     0.008 node 0: ready on shard 0
     0.019 node 2: ready on shard 0
     0.020 node 3: ready on shard 1
     1.000 simulation: requester 5 starts request 1
     2.091 node 4: request 5/1 into lane 0 (epoch 1)
     7.091 simulation: after-admit: node 4, shard -1, needs shard -1
     8.000 simulation: node 1 off (was on shard 1)
     8.000 simulation: node 3 off (was on shard 1)
    14.157 node 2: assigned shard 1 (was 0)
    16.000 simulation: node 3 restarts, its storage wiped
    20.500 node 2: ready on shard 1
    22.000 node 9: something this converter does not know
    30.000 simulation: after-token: node -1, shard -1, needs shard -1
    38.000 simulation: after-token: node -1, shard -1, needs shard -1
    38.000 simulation: after-done: node -1, shard -1, needs shard -1
simulation-result: ok=1 seed=1 nodes=5 shards=2 requests=1 done=1 t_end=39.000 admissions=1 \
moves=1 alive=4
"""
COMMAND = "--stages 2 --P 1 --replication 2 --spares 1 --n-gen 2 --fault kill:1,3@8 --fault restart:3@16"


class FromSimulator(unittest.TestCase):
    def setUp(self):
        self.events, self.left = from_simulator.events_of(PRINTED.splitlines())
        self.run = from_simulator.run_of(self.events, COMMAND, "abc1234", None)

    def test_each_line_is_its_event(self):
        kinds = [e["e"] for e in self.events]
        self.assertEqual(kinds, ["ready"] * 4 + [
            "request", "coordinator", "admitted", "off", "off", "assigned", "on", "ready", "token",
            "request", "off", "off", "assigned", "on", "ready", "token",
            "token", "done", "end"])
        self.assertEqual(self.events[9], {"t": 14.157, "e": "assigned", "node": 2, "shard": 1, "was": 0})
        self.assertEqual(self.events[10], {"t": 16.0, "e": "on", "node": 3, "wiped": True})
        self.assertEqual(self.events[6]["request"], "5/1")
        self.assertEqual(self.events[7], {"t": 14.157, "e": "assigned", "node": 2, "shard": 1, "was": 0})
        self.assertEqual(self.events[8], {"t": 16.0, "e": "on", "node": 3, "wiped": True})
        self.assertEqual([e["n"] for e in self.events if e["e"] == "token"], [1, 2])

    def test_a_line_it_does_not_know_is_counted_and_left_out(self):
        self.assertEqual(self.left, {"node N: something this converter does not know": 1})

    def test_the_run_is_of_its_arguments_and_summary(self):
        self.assertEqual((self.run["stages"], self.run["shards_per_stage"], self.run["nodes"], self.run["tokens"]),
                         (2, 1, 5, 2))
        self.assertEqual(self.run["scene"], {"name": "faults"})
        self.assertEqual(from_simulator.scene_of(["killrand:0.65@100"], 961),
                         {"name": "destroyed", "destroyed": 65, "blows": 1})
        self.assertEqual(from_simulator.scene_of([], 961), {"name": "undisturbed"})
        self.assertEqual(from_simulator.scene_of(["kill:0,4-6@2", "kill:9@7"], 10),
                         {"name": "destroyed", "destroyed": 50, "blows": 2})
        self.assertEqual(from_simulator.scene_of(["killrand:0.7065@100"], 1601, most=True),
                         {"name": "destroyed", "destroyed": 71, "blows": 1, "max": True})

    def test_the_timeline_folds_to_the_runs_summary(self):
        rows = from_simulator.differences(self.run, self.events)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r for r in rows if r[1] != r[2]], [])

    def test_a_run_that_has_not_ended_has_nothing_to_compare(self):
        events, _ = from_simulator.events_of(PRINTED.splitlines()[:-2])
        self.assertIsNone(from_simulator.differences(from_simulator.run_of(events, COMMAND, None, None), events))

    def test_written_and_read_it_is_the_same(self):
        out = io.StringIO()
        playback.write(self.run, self.events, out)
        run, events = playback.read(out.getvalue().splitlines())
        self.assertEqual(events, self.events)
        self.assertEqual(run, {"timeline": 1, **self.run})
        with self.assertRaises(ValueError):
            playback.read(['{"timeline": 2}'])


class Said(unittest.TestCase):
    def test_a_token_is_its_text_and_a_character_in_two_tokens_is_whole_in_the_second(self):
        # " sky", a new line, and the two bytes of "é" a token each
        vocab = ["The", "\u0120sky", "\u010a", "\u00c3", "\u00a9", "<|end|>"]
        self.assertEqual(said.pieces([0, 1, 2, 3, 4, 5], vocab), ["The", " sky", "\n", "", "\u00e9", "<|end|>"])

    def test_the_run_gets_the_text_of_a_prompt_as_long_as_its_own(self):
        events, _ = from_simulator.events_of(PRINTED.splitlines())
        text = {"tokens": 3, "text": "Once", "answer": [" upon", " a", " time", "."]}
        run = from_simulator.run_of(events, COMMAND + " --prompt 3", None, None, text)
        self.assertEqual(run["prompt"], {"tokens": 3, "text": "Once", "answer": [" upon", " a"]})
        with self.assertRaises(SystemExit):
            from_simulator.run_of(events, COMMAND + " --prompt 7", None, None, text)


class MadeUp(unittest.TestCase):
    def test_the_request_is_answered_and_the_times_do_not_go_down(self):
        run, events = made_up.timeline(stages=4, per_stage=4, replication=3, destroyed=50, blows=2, tokens=60)
        self.assertEqual(run["source"], "made-up")
        self.assertEqual(run["nodes"], 48)
        self.assertTrue(all(a["t"] <= b["t"] for a, b in zip(events, events[1:], strict=False)))
        end = playback.fold(run, events)
        self.assertEqual((end["tokens"], end["done"]), (60, 1))
        self.assertEqual(end["alive"], 48 - sum(e["e"] == "off" for e in events))
        self.assertEqual(sum(e["e"] == "stage" for e in events), 4 * 60)

    def test_with_a_requests_text_the_tokens_are_its_answers(self):
        text = {"tokens": 3, "text": "Once", "answer": [" upon", " a", " time", "."]}
        run, events = made_up.timeline(stages=2, per_stage=2, replication=2, destroyed=25, said=text)
        self.assertEqual((run["prompt"], run["tokens"]), (text, 4))
        self.assertEqual(playback.fold(run, events)["tokens"], 4)

    def test_a_longer_prompt_gives_its_first_token_later_and_a_blow_within_it_starts_it_again(self):
        first, blow = {}, {}
        # 1, 100 and 200 pieces: the blow is half way through the answer of the first two, and within the last's prompt
        for prompt in (18, 6400, 12800):
            _, events = made_up.timeline(stages=4, per_stage=4, replication=4, destroyed=65, prompt=prompt)
            first[prompt] = next(e["t"] for e in events if e["e"] == "token")
            blow[prompt] = next(e["t"] for e in events if e["e"] == "off")
            before = sum(e["e"] == "token" and e["t"] < blow[prompt] for e in events)
            self.assertEqual(before, 0 if prompt == 12800 else 10)
            self.assertTrue(any(e["e"] == "replay" for e in events))
        self.assertEqual(blow[12800], 100)
        self.assertLess(first[18], first[6400])
        self.assertLess(first[6400], 100)
        self.assertGreater(first[12800], 200 * 0.7 + 100)

    def test_at_most_a_node_is_left_for_each_shard(self):
        for blows in (1, 3):
            run, events = made_up.timeline(stages=4, per_stage=4, replication=3, destroyed=made_up.MAX, blows=blows,
                                           tokens=100)
            end = playback.fold(run, events)
            self.assertEqual((run["scene"]["max"], end["alive"], end["done"]), (True, 4 * 4, 1))

    def test_none_when_the_request_is_answered_before_the_last_blow(self):
        self.assertIsNone(made_up.timeline(replication=5, destroyed=25, blows=3, tokens=7))
        self.assertIsNotNone(made_up.timeline(replication=5, destroyed=25, blows=1, tokens=7))

    def test_none_when_the_nodes_left_cannot_fill_the_empty_shards(self):
        self.assertIsNone(made_up.timeline(stages=4, per_stage=4, replication=1, destroyed=50))

    def test_packed_it_is_one_file_with_no_link_out(self):
        run, events = made_up.timeline(stages=2, per_stage=2, replication=2, destroyed=25, tokens=2)
        out = io.StringIO()
        playback.write(run, events, out)
        html = pack.packed(out.getvalue())
        self.assertNotIn('src="', html)
        self.assertNotIn('href="', html)
        self.assertIn('id="packed"', html)


if __name__ == "__main__":
    unittest.main()
