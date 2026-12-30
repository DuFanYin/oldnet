"""experiments.record.measured: the numbers the formulas are held against, each read of a record made for it."""

import tempfile
import unittest
from pathlib import Path

from common import line
from experiments import record
from experiments.record import measured, table

STAGES = 3
A_STAGE = 1.0  # s: a decode step on a stage, of which OWN at its all-reduce and HANDOFF at the handoff
OWN, HANDOFF = 0.3, 0.1


def head(nodes=STAGES, prompt=8, command=""):
    said = dict(version=2, source="simulator", stages=STAGES, shards_per_stage=1, nodes=nodes, prompt=prompt, chunk=8)
    return [
        (0.0, "run", "run", said | dict(command=command)),
        *[(0.0, f"node {n}", "assigned", dict(shard=n % STAGES, was=-1)) for n in range(nodes)],
        (0.0, "requester 9", "request", dict(requester=9, prompt=prompt)),
        *[(0.0, f"node {n}", "request_started", dict(requester=9, request=1)) for n in range(nodes)],
    ]


def made(node, number, began, longer=0.0, own=OWN, handoff=HANDOFF):
    """a node's step, `longer` in its compute; how it is told in the record"""
    who, stage = f"node {node}", node % STAGES
    waits = [(record.HANDOFF_ALLREDUCE, handoff)] if stage and handoff else []
    waits += [(0, own)] if own else []
    found, at = [(began, who, "step_started", dict(step=number))], began
    for allreduce, took in waits:
        found.append((at, who, "allreduce_started", dict(step=number, allreduce=allreduce)))
        at += took
        found.append((at, who, "allreduce_done", dict(step=number, allreduce=allreduce)))
    return [*found, (began + A_STAGE + longer, who, "step_done", dict(step=number))]


def token(at, n):
    return (at, "requester 9", "token", dict(requester=9, request=1, n=n))


def run_of(*events):
    text = "\n".join(line.write(time, who, kind, **values) for time, who, kind, values in events)
    return record.Run(sorted(line.read_all(text), key=lambda x: x.time))


def decoded(count, longer_at=lambda number: 0.0):
    """so many steps, one behind the other, each through the stages, a token at the end of each"""
    events, at = [], 0.0
    for number in range(count):
        for stage in range(STAGES):
            longer = longer_at(number) if stage == 0 else 0.0
            events += made(stage, number, at, longer)
            at += A_STAGE + longer
        events.append(token(at, number + 1))
    return events


class Measured(unittest.TestCase):
    def test_a_chunk_more_is_what_the_last_stage_ends_apart_but_for_the_one_that_makes_the_token(self):
        events = head(prompt=32)
        for number, late in enumerate((0.0, 1.5, 3.0, 9.0)):
            for stage in range(STAGES):
                events += made(stage, number, late + stage)
        self.assertAlmostEqual(measured.chunk_s(run_of(*events))[0], 1.5)
        with self.assertRaises(ValueError):
            measured.chunk_s(run_of(*head(prompt=8), *decoded(1)))

    def test_a_first_chunks_parts_add_up_to_a_stage(self):
        between, own, rest = measured.first_chunk_parts_ms(run_of(*head(), *decoded(1)))
        self.assertAlmostEqual(between, HANDOFF * 1e3)
        self.assertAlmostEqual(own, OWN * 1e3)
        self.assertAlmostEqual(between + own + rest, A_STAGE * 1e3)

    def test_what_giving_others_takes_is_the_first_nodes_against_a_node_a_shard(self):
        many = [*head(nodes=2 * STAGES), *made(0, 0, 0.0), *made(1, 0, 1.0, longer=0.05, own=OWN + 0.02)]
        many += [*made(2, 0, 2.0), *made(4, 0, 1.0, longer=3.0)]  # (node 4 is the shard's second)
        rest, waits = measured.giving_others_ms(run_of(*many), run_of(*head(), *decoded(1)))
        self.assertAlmostEqual(rest, 30)
        self.assertAlmostEqual(waits, 20)

    def test_a_node_alone_on_its_shard_is_held_against_the_same_step_with_nobody_gone(self):
        quiet = run_of(*head(nodes=2 * STAGES), *decoded(8))
        gone = [(10.0, "run", "off", dict(node=4, shard=1)), (13.0, "node 3", "ready", dict(shard=0))]
        # alone, from the second token after the last weights on: 0.004 s more
        lost = run_of(*head(nodes=2 * STAGES), *decoded(8), *gone)
        self.assertAlmostEqual(measured.alone_on_its_shard_ms(lost, quiet)[0], 0)
        with self.assertRaises(ValueError):
            measured.alone_on_its_shard_ms(lost, run_of(*head(), *decoded(3)))

    def test_a_boundarys_upkeep_is_what_the_steps_after_it_take_more_than_the_epochs_own(self):
        every = 4 * measured.WITHIN
        command = f"--n-gen 9 --set snapshot_every={every}"
        longer = lambda number: 0.25 if every <= number < every + 8 else 0.0  # noqa: E731
        events = [*head(command=command), *decoded(2 * every, longer)]
        self.assertEqual(measured.snapshot_every(run_of(*events)), every)
        ((positions, more),) = measured.boundaries_s(run_of(*events))
        self.assertEqual(positions, every + 8 - 1)  # a prompt of eight tokens was one step
        self.assertAlmostEqual(more, 8 * 0.25)
        struck = (STAGES * A_STAGE * (every + 2), "run", "off", dict(node=0, shard=0))
        self.assertEqual(list(measured.boundaries_s(run_of(*events, struck))), [])
        self.assertEqual(measured.snapshot_every(run_of(*head())), measured.SNAPSHOT_EVERY)

    def test_a_replayed_step_is_one_without_an_all_reduce_of_a_node_that_came(self):
        came = [
            (5.0, "run", "off", dict(node=1, shard=1)),
            (6.0, "node 3", "assigned", dict(shard=1, was=0)),
            (6.0, "node 3", "request_started", dict(requester=9, request=1)),
        ]
        replayed = [
            (6.0 + 0.1 * n + at, "node 3", kind, dict(step=n))
            for n in (1, 2)
            for at, kind in ((0, "step_started"), (0.09, "step_done"))
        ]
        run = run_of(*head(nodes=4), *decoded(4), *came, *replayed)
        for value in measured.replayed_step_ms(run):
            self.assertAlmostEqual(value, 90)

    def test_a_number_whose_run_is_not_there_is_said_to_be_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "first-256").mkdir()
            said = list(measured.read_numbers(Path(directory)))
            self.assertEqual(len(said), len(measured.NUMBERS))
            self.assertTrue(all(x.startswith("# ") for x in said))


class Faults(unittest.TestCase):
    def test_each_fault_has_its_own_row(self):
        faults = [
            (4.0, "run", "off", dict(node=3, shard=0)),
            (4.1, "run", "off", dict(node=4, shard=1)),
            (4.5, "node 5", "assigned", dict(shard=1, was=2)),
            (5.5, "node 5", "ready", dict(shard=1)),
            (13.0, "run", "stop", dict(nodes=[1])),
        ]
        first, second = table.fault_rows(run_of(*head(nodes=6), *decoded(8), *faults))
        self.assertEqual((first["kind"], first["count"], first["after_token"], first["moves"]), ("off", 2, 1, 1))
        self.assertAlmostEqual(first["into"], 1.0)
        self.assertAlmostEqual(first["next_token"], 2.0)
        self.assertAlmostEqual(first["later"], 0.0)
        self.assertAlmostEqual(first["last_ready"], 1.5)
        self.assertEqual((second["kind"], second["moves"]), ("stop", 0))
        self.assertNotIn("last_ready", second)


if __name__ == "__main__":
    unittest.main()
