"""experiments.record: a run's record read, where the time of its steps went, and the run in one row."""

import io
import re
import unittest
from pathlib import Path

from common import line
from experiments import record
from experiments.record import steps, table

ROOT = Path(__file__).resolve().parents[3]

# Two stages of one shard, a node on each (0 and 1) and a second node on stage 1 (3, whose home it is not: 3 % 2 = 1 is,
# so it comes first there by its home and node 1 before it by number). A prompt of one step, then two decode steps.
RUN = [
    (
        0.0,
        "run",
        "run",
        dict(
            version=2,
            source="simulator",
            stages=2,
            shards_per_stage=1,
            nodes=4,
            shards_per_node=1,
            requests=1,
            tokens=2,
            prompt=4,
            chunk=8,
        ),
    )
]
START = [(0.0, f"node {n}", "assigned", dict(shard=n % 2, was=-1)) for n in (0, 1, 3)]
ASKED = [
    (1.0, "requester 4", "request", dict(requester=4, tokens=2, prompt=4)),
    *[(1.1, f"node {n}", "request_started", dict(requester=4, request=1)) for n in (0, 1, 3)],
]


def step(node, number, started, waits, ended):
    """a node's events of one step: waits is [(all-reduce, from, until)]"""
    who = f"node {node}"
    found = [(started, who, "step_started", dict(step=number))]
    for allreduce, since, until in waits:
        found += [
            (since, who, "allreduce_started", dict(step=number, allreduce=allreduce)),
            (until, who, "allreduce_done", dict(step=number, allreduce=allreduce)),
        ]
    return found + [(ended, who, "step_done", dict(step=number))]


STEPS = [
    *step(0, 0, 1.1, [(0, 1.3, 1.5)], 2.0),
    *step(1, 0, 2.0, [(254, 2.0, 2.2), (0, 2.5, 2.6), (255, 2.8, 2.9)], 3.0),
    *step(3, 0, 2.0, [(254, 2.0, 2.4), (0, 2.5, 2.6)], 3.5),
    (3.0, "requester 4", "token", dict(requester=4, request=1, n=1)),
    *step(0, 1, 3.1, [(0, 3.2, 3.4)], 4.0),
    *step(1, 1, 4.25, [(254, 4.25, 4.5), (0, 4.6, 4.7), (255, 4.8, 4.9)], 5.0),
    (5.0, "requester 4", "token", dict(requester=4, request=1, n=2)),
    (5.0, "requester 4", "done", dict(requester=4, request=1, tokens=2)),
]


def run_of(events):
    text = "\n".join(line.write(time, who, kind, **values) for time, who, kind, values in events)
    return record.Run(sorted(line.read_all(text), key=lambda x: x.time))


class Record(unittest.TestCase):
    def test_the_two_all_reduces_that_are_not_a_stages_own_are_numbered_as_the_protocol_numbers_them(self):
        names = (ROOT / "protocol" / "base" / "names.h").read_text()
        found = {name: int(number) for name, number in re.findall(r"constexpr uint8_t (\w+_allreduce) = (\d+);", names)}
        self.assertEqual(
            found, {"handoff_allreduce": record.HANDOFF_ALLREDUCE, "head_allreduce": record.HEAD_ALLREDUCE}
        )

    def test_a_request_is_asked_when_its_requester_began_and_has_its_tokens(self):
        run = run_of(RUN + START + ASKED + STEPS)
        (request,) = run.requests.values()
        self.assertEqual((request.requester, request.number, request.asked, request.prompt), (4, 1, 1.0, 4))
        self.assertEqual((request.tokens, request.done), ([3.0, 5.0], 5.0))
        self.assertEqual(run.prompt_steps(request), 1)

    def test_a_request_that_a_node_named_before_its_requesters_line_was_read_is_the_one_asked_then(self):
        early = [(0.999, "node 0", "request_started", dict(requester=4, request=1))]
        (request,) = run_of(RUN + START + early + ASKED + STEPS).requests.values()
        self.assertEqual((request.asked, request.prompt), (1.0, 4))
        (request,) = run_of(RUN + START + early + ASKED[:1]).requests.values()  # and it never had a token
        self.assertEqual((request.asked, request.prompt), (1.0, 4))

    def test_a_requesters_own_line_says_which_of_its_requests_it_asked_last(self):
        again = [
            (4.0, "requester 4", "request", dict(requester=4, tokens=2, prompt=12)),
            (3.999, "node 0", "request_started", dict(requester=4, request=2)),
            (6.0, "requester 4", "token", dict(requester=4, request=2, n=1)),
        ]
        first, second = run_of(RUN + START + ASKED + STEPS[:10] + again).requests.values()
        self.assertEqual((first.number, first.asked, first.prompt), (1, 1.0, 4))
        self.assertEqual((second.number, second.asked, second.prompt, second.tokens), (2, 4.0, 12, [6.0]))

    def test_a_step_has_its_waits_apart_and_the_rest_is_what_is_left(self):
        run = run_of(RUN + START + ASKED + STEPS)
        (at_0,) = [s for s in run.steps[(4, 1), 0] if s.node == 1]
        self.assertAlmostEqual(at_0.handoff_wait, 0.2)
        self.assertAlmostEqual(at_0.allreduce_waits[0], 0.2)
        self.assertEqual(at_0.allreduce_waits[1], 2)
        self.assertAlmostEqual(at_0.rest, 1.0 - 0.4)

    def test_a_step_that_was_cut_short_is_not_one(self):
        cut = [
            (1.2, "node 0", "step_started", dict(step=0)),
            (1.3, "node 0", "allreduce_started", dict(step=0, allreduce=0)),
            (1.4, "node 0", "dropped", dict(cache=-1)),
            (1.4, "node 0", "allreduce_done", dict(step=0, allreduce=0)),  # of no step under way: not read
            (1.6, "node 0", "step_done", dict(step=0)),
        ]
        run = run_of(RUN + START + ASKED + cut)
        self.assertEqual(dict(run.steps), {})

    def test_a_kv_cache_made_from_a_snapshot_is_kept_and_is_no_step(self):
        installed = [
            (1.2, "node 0", "installed", dict(step=7)),
            (1.3, "node 0", "step_started", dict(step=8)),
            (1.6, "node 0", "step_done", dict(step=8)),
        ]
        run = run_of(RUN + START + ASKED + installed)
        self.assertEqual(run.installed, [(1.2, 0, 7)])
        self.assertEqual([step for _, step in run.steps], [8])

    def test_a_stage_goes_by_its_first_nodes_or_by_all(self):
        run = run_of(RUN + START + ASKED + STEPS)
        (request,) = run.requests.values()
        self.assertEqual([s.node for s in steps.by_stage(run, request, 0)], [0, 1])
        self.assertEqual([s.node for s in steps.by_stage(run, request, 0, "all")], [0, 3])
        self.assertIsNone(steps.by_stage(run, request, 2))

    def test_a_decode_steps_four_parts_add_up_to_what_it_took(self):
        run = run_of(RUN + START + ASKED + STEPS)
        (request,) = run.requests.values()
        ((number, took, _, _),) = found = steps.decode(run, request)
        sums = steps.decode_sums(run, found)
        self.assertEqual((number, took), (1, 2.0))
        self.assertAlmostEqual(sums.before_start, 0.1 + 0.25)
        self.assertAlmostEqual(sums.handoff_wait, 0.25)
        self.assertAlmostEqual(sums.allreduce_wait, 0.2 + 0.2)
        self.assertEqual(sums.allreduces, 3)
        self.assertAlmostEqual(sums.before_start + sums.handoff_wait + sums.allreduce_wait + sums.rest, took)
        out = io.StringIO()
        steps.print_request(run, request, "first", out)
        self.assertIn("a decode step on average of 1: 2.000 s", out.getvalue())
        self.assertIn(
            "the prompt's 1 steps: the first leaves the last stage 2.000 s after the request began", out.getvalue()
        )

    def test_a_run_in_one_row(self):
        fault = [(3.5, "run", "off", dict(node=1, shard=1)), (3.6, "node 3", "ready", dict(shard=1))]
        found = table.row(run_of(RUN + START + ASKED + STEPS + fault))
        self.assertEqual(
            {k: found[k] for k in ("nodes", "shards", "destroyed", "requests", "done", "moves")},
            dict(nodes=4, shards=2, destroyed=1, requests=1, done=1, moves=0),
        )
        self.assertEqual((found["first"], found["total"], found["fault_at"], found["next_token"]), (2.0, 4.0, 2.5, 1.5))
        self.assertNotIn("token", found)  # no two tokens before the fault
        self.assertNotIn("last_ready", found)  # the node that was ready had not moved


if __name__ == "__main__":
    unittest.main()
