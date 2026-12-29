"""experiments.record.recoveries: a run's recoveries of its record, each with its three parts and its stalls.

docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import unittest

from common import line
from experiments import record
from experiments.record import recoveries
from experiments.record.recoveries import CATCHING_UP, FINDING, LOADING

# Two stages of two shards, two nodes a shard: node n starts on shard n mod 4; the requesters are endpoints 8 and 9. A
# prompt of one step and three more tokens: steps 0 to 3. (tests/experiments/playback/page_test.js has the same run.)
RUN = [
    (
        0.0,
        "run",
        "run",
        dict(
            version=2,
            source="simulator",
            stages=2,
            shards_per_stage=2,
            nodes=8,
            shards_per_node=1,
            requests=1,
            tokens=4,
            prompt=7,
            chunk=8,
        ),
    )
]
NODES, STAGE = range(8), [[0, 1, 4, 5], [2, 3, 6, 7]]


def up(stores=lambda n: [n % 4], tables=lambda n: [0] if n in (0, 5) else []):
    """every node starts, with a storage, and is ready on its home shard; only the first stage has tables"""
    return [
        event
        for n in NODES
        for event in [
            (0.1, f"node {n}", "start", dict(incarnation=1)),
            (0.1, f"node {n}", "assigned", dict(shard=n % 4, was=-1)),
            (0.1, f"node {n}", "storage", dict(shards=stores(n), tables=tables(n))),
            (0.5, f"node {n}", "ready", dict(shard=n % 4)),
        ]
    ]


def asked(requester=8):
    return [(2.0, f"requester {requester}", "request", dict(requester=requester, tokens=4, prompt=7))]


def taken(requester=8):
    return [(2.05, f"node {n}", "request_started", dict(requester=requester, request=1)) for n in NODES]


def step(stage, number, since, until, nodes=None):
    """the nodes of a stage begin a step and are through it"""
    nodes = STAGE[stage] if nodes is None else nodes
    return [
        *((since, f"node {n}", "step_started", dict(step=number)) for n in nodes),
        *((until, f"node {n}", "step_done", dict(step=number)) for n in nodes),
    ]


def token(time, n, requester=8):
    return (time, f"requester {requester}", "token", dict(requester=requester, request=1, n=n))


BEFORE = [
    *step(0, 0, 2.1, 2.5),
    *step(1, 0, 2.6, 3.0),
    token(3.0, 1),
    *step(0, 1, 3.1, 3.5),
    *step(1, 1, 3.6, 4.0),
    token(4.0, 2),
    *step(0, 2, 4.1, 4.5),
]
# shard 2's two nodes end as stage 1 is to compute step 2; node 4 goes there, pulls the weights, loads them, and
# computes steps 0 and 1 again
BLOW = [(4.5, "run", "off", dict(node=2, shard=2)), (4.5, "run", "off", dict(node=6, shard=2))]
COMES = [
    (5.5, "node 4", "assigned", dict(shard=2, was=0)),
    (5.5, "node 4", "dropped", dict(cache=2)),
    (5.5, "node 4", "pulled", dict(shard=2, done=0, of=10)),
    (7.5, "node 4", "pulled", dict(shard=2, done=10, of=10)),
    (7.5, "node 4", "storage", dict(shards=[0, 2], tables=[])),
    (8.0, "node 4", "ready", dict(shard=2)),
    *step(1, 0, 8.0, 8.2, [4]),
    *step(1, 1, 8.2, 8.4, [4]),
    *step(1, 2, 8.5, 9.0, [3, 7, 4]),
    token(9.0, 3),
]


def run_of(events):
    text = "\n".join(line.write(time, who, kind, **values) for time, who, kind, values in events)
    return record.Run(record.in_time(line.read_all(text)))


def near(numbers):
    return [round(x, 6) for x in numbers]


class Recoveries(unittest.TestCase):
    def test_a_blow_the_node_that_comes_and_its_catching_up(self):
        run = run_of(RUN + up() + asked() + taken() + BEFORE + BLOW + COMES)
        (found,) = recoveries.recoveries(run)
        self.assertEqual((found.request, found.begins, found.ends, found.next_token), ((8, 1), 4.5, 8.4, 9.0))
        self.assertEqual(found.parts, [(4.5, FINDING), (5.5, LOADING), (8.0, CATCHING_UP)])
        self.assertEqual(near(found.spent(9.0)), [1.0, 2.5, 0.4])
        # one stall: nothing came to the requester, and no stage was through a further step. The step its last stage
        # had not made is 2; shard 2, with no node, was behind by both steps its stage was through; one copy of weights
        # was to come: to the shard no node was on, then to the node that came there
        (stall,) = found.stalls
        self.assertEqual((stall.since, stall.until, stall.next, stall.behind, stall.pulls), (4.5, 8.4, 2, 2, 1))
        # no node that ran stored shard 2's weights: nothing bounds how long that takes
        self.assertFalse(found.is_timed)

    def test_a_recovery_that_the_nodes_left_can_make_is_timed_and_one_that_did_not_end_goes_on(self):
        two = up(lambda n: [n % 4, (n + 2) % 4])
        (found,) = recoveries.recoveries(run_of(RUN + two + asked() + taken() + BEFORE + BLOW + COMES))
        self.assertTrue(found.is_timed)
        # the tables of the one stage that has any are with the two nodes that end: no node left can read a prompt
        lost = up(lambda n: [n % 4, (n + 2) % 4], tables=lambda n: [0] if n in (2, 6) else [])
        (found,) = recoveries.recoveries(run_of(RUN + lost + asked() + taken() + BEFORE + BLOW + COMES))
        self.assertFalse(found.is_timed)
        (found,) = recoveries.recoveries(run_of(RUN + two + asked() + taken() + BEFORE + BLOW + COMES[:1]))
        self.assertTrue(found.ends != found.ends and found.stalls[0].until != found.stalls[0].until)
        self.assertEqual(near(found.spent(7.0)), [1.0, 1.5, 0.0])

    def test_a_node_that_installs_a_snapshot_has_caught_up_to_its_step(self):
        two = up(lambda n: [n % 4, (n + 2) % 4])
        installs = [x for x in COMES if x[1:3] != ("node 4", "step_started") and x[1:3] != ("node 4", "step_done")]
        installs += [(8.1, "node 4", "installed", dict(step=1)), *step(1, 2, 8.5, 9.0, [4])]
        (found,) = recoveries.recoveries(run_of(RUN + two + asked() + taken() + BEFORE + BLOW + installs))
        self.assertEqual((found.ends, found.parts), (8.1, [(4.5, FINDING), (5.5, LOADING), (8.0, CATCHING_UP)]))
        self.assertEqual(near(found.spent(9.0)), [1.0, 2.5, 0.1])

    def test_a_token_and_a_further_loss_begin_a_new_stall(self):
        more = [
            token(5.0, 3),  # (one that was on its way)
            (6.0, "run", "off", dict(node=3, shard=3)),
            (6.0, "run", "off", dict(node=7, shard=3)),
        ]
        (found,) = recoveries.recoveries(run_of(RUN + up() + asked() + taken() + BEFORE + BLOW + more + COMES))
        self.assertEqual([(s.since, s.until) for s in found.stalls[:3]], [(4.5, 5.0), (5.0, 6.0), (6.0, 9.0)])
        self.assertEqual((found.stalls[2].pulls, found.stalls[3].since), (2, 9.0))
        # shard 3 has no node to the end, and none is on its way there once shard 2 has its own
        self.assertEqual(found.parts, [(4.5, FINDING), (5.5, LOADING), (8.0, FINDING)])
        self.assertNotEqual(found.ends, found.ends)

    def test_a_node_stopped_is_not_there_and_its_recovery_is_not_timed(self):
        stop = [(4.5, "run", "stop", dict(node=n, frozen=0)) for n in (2, 6)]
        cont = [(6.0, "run", "cont", dict(node=n)) for n in (2, 6)]
        (found,) = recoveries.recoveries(run_of(RUN + up() + asked() + taken() + BEFORE[:-8] + stop + cont))
        self.assertEqual((found.begins, found.ends, found.parts, found.is_timed), (4.5, 6.0, [(4.5, FINDING)], False))

    def test_a_cut_stops_the_clock(self):
        two = up(lambda n: [n % 4, (n + 2) % 4])
        cut = [(4.0, "run", "cut", dict(id=0, a=[1], b=[0, 2, 3, 4, 5, 6, 7, 8], oneway=0, for_good=0))]
        (found,) = recoveries.recoveries(run_of(RUN + two + asked() + taken() + BEFORE + cut + BLOW + COMES))
        self.assertFalse(found.is_timed)

    def test_each_request_under_way_has_its_own(self):
        both = asked() + asked(9) + taken()
        first, second = recoveries.recoveries(run_of(RUN + up() + both + BEFORE + BLOW + COMES))
        # the nodes compute requester 8's; requester 9's waits its turn, has nothing to catch up with, and is not timed
        self.assertEqual((first.request[0], first.ends, second.request[0], second.ends), (8, 8.4, 9, 8.0))
        self.assertEqual((second.parts, second.is_timed), ([(4.5, FINDING), (5.5, LOADING)], False))

    def test_before_every_shard_had_a_node_and_with_no_request_there_is_none(self):
        self.assertEqual(recoveries.recoveries(run_of(RUN + up() + BLOW)), [])
        # shard 2 has no node ready until 3 s, after the request is asked: the run's start, not a loss
        starting = [event for event in up() if event[1] not in ("node 2", "node 6") or event[2] != "ready"]
        late = [(3.0, "node 2", "ready", dict(shard=2))]
        self.assertEqual(recoveries.recoveries(run_of(RUN + starting + asked() + late)), [])

    def test_a_request_that_is_over_recovers_no_more(self):
        done = [(6.0, "requester 8", "done", dict(requester=8, request=1, tokens=4))]
        (found,) = recoveries.recoveries(run_of(RUN + up() + asked() + taken() + BEFORE + BLOW + done + COMES))
        self.assertEqual((found.ends, found.parts), (6.0, [(4.5, FINDING), (5.5, LOADING)]))


if __name__ == "__main__":
    unittest.main()
