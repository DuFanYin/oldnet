"""experiments.record.verdict: whether a run passed, rule by rule, of its record; the same verdict as the simulator's
own, which its oracle comes to while the run goes; and experiments.record.parts, the table of a batch's recoveries.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import re
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from common import line
from experiments import BUILD, ROOT, record
from experiments.record import parts, table, verdict
from experiments.record.recoveries import Recovery, Stall
from experiments.record.verdict import BROKEN, OK, UNKNOWN
from tests.experiments.record.test_recoveries import BEFORE, BLOW, COMES, RUN, asked, run_of, step, taken, token, up

SMALL = "--stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 4 --shards-per-node 3 --n-gen 20"

# a node's lines of two steps, with its counts of them at the end
NODE = [
    (0.005, "node 1", "start", dict(incarnation=1)),
    (0.005, "node 1", "assigned", dict(shard=1, was=-1)),
    (1.2, "node 1", "request_started", dict(requester=4, request=1)),
    (1.3, "node 1", "step_started", dict(step=0)),
    (2.0, "node 1", "step_done", dict(step=0)),
    (2.0, "node 1", "step_started", dict(step=1)),
    (9.0, "node 1", "step_done", dict(step=1)),
]
COUNTS = (26.1, "node 1", "counts steps", dict(decode_steps=1, decode_tokens=1, prompt_steps=1, prompt_tokens=7))

TWO_SHARDS = up(lambda n: [n % 4, (n + 2) % 4])  # each node stores another shard too: one lost can be made again
AFTER = [
    *step(0, 3, 9.1, 9.5, [0, 1, 5]),
    *step(1, 3, 9.6, 10.0, [3, 7, 4]),
    token(10.0, 4),
    (10.0, "requester 8", "done", dict(requester=8, request=1, tokens=4)),
    (10.0, "run", "end", dict(took=8.0)),
]
WHOLE = RUN + TWO_SHARDS + asked() + taken() + BEFORE + BLOW + COMES + AFTER


def bound(detect_s=2.0, pull_s=1.0, load_s=1.0):
    return [
        (
            0.0,
            "run",
            "bound",
            dict(detect_s=detect_s, pull_s=pull_s, max_pulls=3, load_s=load_s, token_s=0.5, chunk_s=1.0),
        )
    ]


def rule(name, events):
    return next(r for r in verdict.verdict(run_of(events)) if r.name == name)


def simulated(arguments, directory):
    """a simulated run's events file"""
    events = Path(directory) / "run.events"
    r = subprocess.run([BUILD / "simulate", *arguments.split(), "--events", events], capture_output=True, text=True)
    return events, r


class Rules(unittest.TestCase):
    def test_answers(self):
        def tokens(*values):
            return [
                (3.0 + n, "requester 8", "token", dict(requester=8, request=1, n=n + 1, value=v))
                for n, v in enumerate(values)
            ]

        expected = [(0.0, "run", "expected", dict(requester=8, ask=1, tokens=[5, 6, 7, 8]))]
        self.assertEqual(rule("answers", RUN + expected + asked() + tokens(5, 6, 7, 8)).state, OK)
        self.assertEqual(rule("answers", RUN + expected + asked() + tokens(5, 6)).state, OK)  # as far as it has
        wrong = rule("answers", RUN + expected + asked() + tokens(5, 9, 7))
        self.assertEqual((wrong.state, wrong.first), (BROKEN, "request 1 of requester 8: token 2 is 9, not 6"))
        self.assertEqual(rule("answers", RUN + expected + asked() + tokens(5, 6, 7, 8, 8)).state, BROKEN)
        # a run that does not say what was to come, or a record whose tokens do not say which they are
        self.assertEqual(rule("answers", RUN + asked() + tokens(5, 6)).state, UNKNOWN)
        self.assertEqual(rule("answers", RUN + expected + asked() + [token(3.0, 1)]).state, UNKNOWN)

    def test_finished(self):
        some, all_of_them = [token(3.0 + n, n + 1) for n in range(3)], [token(3.0 + n, n + 1) for n in range(4)]
        self.assertEqual(rule("finished", RUN + asked() + all_of_them).state, OK)
        self.assertEqual(rule("finished", RUN + asked() + some).first, "1 request(s) did not end")
        self.assertEqual(rule("finished", RUN + asked()).state, BROKEN)
        # a run made so that its requests cannot end: one that did is what is wrong
        stops = [(0.0, "run", "run", {**RUN[0][3], "stops": 1})]
        self.assertEqual(rule("finished", stops + asked() + some).state, OK)
        self.assertEqual(rule("finished", stops + asked() + all_of_them).state, BROKEN)
        # a request whose requester's process was ended is not to end
        expected = [(0.0, "run", "expected", dict(requester=8, ask=1, tokens=[5, 6, 7, 8]))]
        gone = [(5.0, "run", "off", dict(requester=8))]
        self.assertEqual(rule("finished", RUN + expected + asked() + some + gone).state, OK)
        self.assertEqual(rule("finished", RUN + expected + asked() + some).state, BROKEN)
        # ... nor one that its requester gave up for another: of a requester's, the one it asked last is to end
        both = expected + [(0.0, "run", "expected", dict(requester=8, ask=2, tokens=[5, 6, 7, 8]))]
        again = [(2.5, "requester 8", "request", dict(requester=8, tokens=4, prompt=7))]
        self.assertEqual(rule("finished", RUN + both + asked() + again + all_of_them).state, OK)
        self.assertEqual(rule("finished", RUN + both + asked() + again + some).state, BROKEN)
        self.assertEqual(rule("finished", RUN + both + asked() + all_of_them).state, BROKEN)  # the second not asked

    def test_checks(self):
        self.assertEqual(rule("checks", RUN + asked()).state, OK)
        wrong = rule("checks", RUN + asked() + [(3.0, "node 2", "wrong", dict(text="a sum is another's"))])
        self.assertEqual((wrong.state, wrong.count, wrong.first), (BROKEN, 1, "node 2 at 3.000 s: a sum is another's"))

    def test_steps(self):
        self.assertEqual(rule("steps", RUN + NODE + [COUNTS]).state, OK)
        self.assertEqual(rule("steps", RUN + NODE).state, UNKNOWN)  # one killed has no counts at its end
        # an older simulation's counts, of the device over all its processes, are not held to a process's events
        self.assertEqual(rule("steps", RUN + NODE + [(26.1, "node 1", "counts steps", dict(steps=9))]).state, UNKNOWN)
        # a step its compute side counted and no event says begun
        fewer = rule("steps", RUN + [x for x in NODE if x[2:] != ("step_started", dict(step=1))] + [COUNTS])
        self.assertEqual(
            (fewer.state, fewer.first),
            (BROKEN, "node 1 at 26.100 s: through 2 steps, its compute side counted 2, begun 1"),
        )
        # one restarted counts from its start: its counts are held to the events of its last process
        again = [
            (20.0, "node 1", "start", dict(incarnation=2)),
            (21.0, "node 1", "step_started", dict(step=2)),
            (26.1, "node 1", "counts steps", dict(decode_steps=0, prompt_steps=0)),
        ]
        self.assertEqual(rule("steps", RUN + NODE + again).state, OK)
        self.assertEqual(rule("steps", RUN + NODE + again[:2] + [COUNTS]).state, BROKEN)
        # one killed after its last counts: the steps it went through since are not held against them
        early = (1.5, "node 1", "counts steps", dict(decode_steps=0, prompt_steps=1))
        self.assertEqual(rule("steps", RUN + NODE + [early]).state, OK)
        # counts in the middle that are behind the events of their time
        behind = (25.0, "node 1", "counts steps", dict(decode_steps=0, prompt_steps=0))
        self.assertEqual(rule("steps", RUN + NODE + [behind, COUNTS]).state, BROKEN)

    def test_the_order_of_a_nodes_events_is_the_protocols(self):
        """EVENT_ORDER against the events that protocol/node/state.h lists in the order they are to be read"""
        header = (ROOT / "protocol" / "node" / "state.h").read_text()
        listed = header.partition("in the order it is to be read:")[2].partition("std::vector<NodeEvent>")[0]
        self.assertEqual(re.findall(r"(?m)^//   ([a-z_]+) {2,}\w", listed), list(verdict.EVENT_ORDER))
        self.assertEqual(list(verdict.EVENT_ORDER.values()), sorted(verdict.EVENT_ORDER.values()))

    def test_kv_cache_rollbacks(self):
        def rollbacks(*events):
            return verdict.count_rollbacks([line.read(line.write(t, "node 1", kind, **v)) for t, kind, v in events])

        begins = [
            (1.0, "start", {"incarnation": 1}),
            (1.0, "assigned", {"shard": 1, "was": -1}),
            (2.0, "request_started", {"requester": 4, "request": 1}),
            (2.0, "step_started", {"step": 0}),
            (3.0, "step_done", {"step": 0}),
            (3.0, "step_started", {"step": 1}),
            (4.0, "step_done", {"step": 1}),
        ]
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
        for_others = rule("rollbacks", RUN + NODE + [(9.5, "node 1", "dropped", dict(cache=1))])
        self.assertEqual((for_others.state, for_others.count), (BROKEN, 1))

    def test_released(self):
        def held(node, time, requests=0, caches=0, log=0, snapshots=0):
            return [
                (time, f"node {node}", "counts held", dict(held_requests=requests, held_kv_caches=caches)),
                (
                    time,
                    f"node {node}",
                    "counts storage",
                    dict(
                        storage_waited_ns=0,
                        stored_weights_bytes=4096,
                        stored_snapshots_bytes=snapshots,
                        stored_log_bytes=log,
                    ),
                ),
            ]

        self.assertEqual(rule("released", WHOLE).state, UNKNOWN)  # no node said what it held afterwards
        # ... one said it as the requests ended, before the run's `end`; said after it, in the same millisecond, it
        # counts
        self.assertEqual(rule("released", WHOLE[:-1] + held(0, 10.0, 1) + WHOLE[-1:]).state, UNKNOWN)
        self.assertEqual(rule("released", WHOLE + held(0, 10.0, 1)).state, BROKEN)
        self.assertEqual(rule("released", WHOLE + held(0, 12.0, 1) + held(0, 14.0) + held(1, 14.0)).count, 2)
        self.assertEqual(rule("released", WHOLE + held(0, 12.0) + held(0, 14.0, 1)).state, BROKEN)
        kept = rule("released", WHOLE + held(0, 14.0) + held(1, 14.0, caches=1, log=64))
        self.assertEqual(kept.first, "node 1 still holds held_kv_caches 1, stored_log_bytes 64")
        kept = rule("released", WHOLE + held(0, 14.0, snapshots=512))
        self.assertEqual(kept.first, "node 0 still holds stored_snapshots_bytes 512")
        # a node whose process ended is not asked, nor one that a cut never healed keeps from the others
        self.assertEqual(rule("released", WHOLE + held(2, 14.0, 1) + held(0, 14.0)).state, OK)
        for_good = [(9.2, "run", "cut", dict(id=0, a=[1], b=[0, 3, 4, 5, 7, 8], oneway=0, for_good=1))]
        self.assertEqual(rule("released", WHOLE + for_good + held(1, 14.0, 1) + held(0, 14.0)).state, OK)
        healed = [(9.2, "run", "cut", dict(id=0, a=[1], b=[0], oneway=0, for_good=0)), (9.4, "run", "heal", dict(id=0))]
        self.assertEqual(rule("released", WHOLE + healed + held(1, 14.0, 1)).state, BROKEN)
        # a requester whose process ended with its request under way: the nodes were not told that it is over
        expected = [(0.0, "run", "expected", dict(requester=8, ask=1, tokens=[5, 6, 7, 8]))]
        left = WHOLE[:-3] + [(9.5, "run", "off", dict(requester=8)), (10.0, "run", "end", dict(took=8.0))]
        self.assertEqual(rule("released", expected + left + held(0, 14.0, 1)).state, UNKNOWN)
        self.assertEqual(rule("finished", expected + left + held(0, 14.0, 1)).state, OK)
        # a run whose requests did not end is not held to it
        self.assertEqual(
            rule("released", WHOLE[:-3] + [(10.0, "run", "end", dict(took=8.0))] + held(0, 14.0, 1)).state, UNKNOWN
        )

    def test_a_recovery_is_held_to_the_bound_as_a_whole(self):
        # the stall is from 4.5 s to 8.4 s. One copy of the weights to come; step 2 not made, and the shard with no
        # node behind by two steps: the prompt's chunk and a token made again, and step 2 through both stages
        run = run_of(WHOLE + bound())
        (found,) = verdict.recoveries(run)
        self.assertEqual(verdict.limits(run, found, found.stalls[0]), [2.0, 1.0 + 1.0, 0.5 + (1.0 + 0.5 + 0.5)])
        in_time = rule("recoveries", WHOLE + bound())
        self.assertEqual((in_time.state, in_time.count), (OK, 1))
        slow = rule("recoveries", WHOLE + bound(0.5, 0.3, 0.5))
        self.assertEqual(
            (slow.state, slow.first),
            (BROKEN, "request 1 from 4.500 s stood for 3.9 s; a recovery takes 3.8 s at the most"),
        )
        # 2.5 s of loading against the 2 s of the bound's loading, within a whole that is in time: nothing is broken
        self.assertTrue(verdict.passed(run))
        # no bound, and one that nothing bounds
        self.assertEqual(rule("recoveries", WHOLE).state, UNKNOWN)
        alone = RUN + up() + asked() + taken() + BEFORE + BLOW + COMES + AFTER + bound(0.1, 0.1, 0.1)
        self.assertEqual((rule("recoveries", alone).state, rule("recoveries", alone).count), (OK, 0))
        self.assertEqual(rule("recoveries", RUN + TWO_SHARDS + asked()).state, OK)  # none

    def test_the_limit_of_a_stall_is_the_bound_as_the_oracle_reckons_it(self):
        """the cases of tests/planning/recovery_bound_test.cpp's recovery_bound_allows_a_time_by_what_was_lost: a
        prompt of 20 tokens in chunks of 8 has steps 0 to 2, and with 40 tokens the last step is 41"""
        run = run_of(
            [
                (
                    0.0,
                    "run",
                    "run",
                    dict(
                        version=2,
                        source="simulator",
                        stages=3,
                        shards_per_stage=3,
                        nodes=22,
                        shards_per_node=3,
                        requests=1,
                        tokens=40,
                        prompt=20,
                        chunk=8,
                    ),
                ),
                (0.0, "run", "bound", dict(detect_s=24, pull_s=17, max_pulls=5, load_s=15, token_s=2, chunk_s=3)),
            ]
        )

        def longest(next_step, behind, pulls):
            return sum(verdict.limits(run, Recovery((8, 1), 0.0), Stall(0.0, next_step, behind=behind, pulls=pulls)))

        self.assertEqual(longest(10, 0, 0), 24 + 15 + 2 + 2 * 2)
        self.assertEqual(longest(10, 10, 0), 24 + 15 + 3 * 3 + 8 * 2 + 2 * 2)
        self.assertEqual(longest(10, 0, 2), longest(10, 0, 0) + 34)
        self.assertEqual(longest(10, 0, 9), longest(10, 0, 0) + 85)
        self.assertEqual(longest(42, 0, 0), longest(41, 0, 0))  # only a token on its way

    def test_problems_and_the_whole(self):
        said = [
            (10.0, "run", "problem", dict(kind="stall", text="request 1 stands still")),
            (10.0, "run", "problem", dict(kind="stall", text="request 2 stands still")),
            (10.0, "run", "problem", dict(kind="idle", text="node 3 is idle")),
        ]
        found = rule("problems", WHOLE + said)
        self.assertEqual(
            (found.state, found.count, found.first), (BROKEN, 3, "stall: request 1 stands still; idle: node 3 is idle")
        )
        self.assertFalse(verdict.passed(run_of(WHOLE + said)))
        self.assertTrue(verdict.passed(run_of(WHOLE)))  # what is unknown breaks nothing
        row = table.row(run_of(WHOLE + bound() + said))
        self.assertEqual((row["ok"], row["problems"], row["wrong"], row["alive"]), (0, "stall:2,idle:1", 0, 6))
        self.assertEqual(
            [round(row[f"recovery_{name}"], 6) for name in ("finding", "loading", "catching_up")], [1.0, 2.5, 0.4]
        )


class AsTheSimulatorJudges(unittest.TestCase):
    """The record's verdict is the simulator's own (its `end` says ok), and what both count is the same."""

    def test_runs_that_pass_and_one_that_does_not(self):
        # with each, how many of its recoveries the record holds to the run's bound: a shard's two nodes killed is
        # one; of two requests at once, one's requester stopped and the other's not always the one the nodes
        # compute, or with two nodes cut off, none is
        for arguments, broken, timed in (
            ("", [], 0),
            ("--fault kill:4,13@10", [], 1),
            ("--fault wipe:4@10-11 --fault kill:3,12,21@14", [], 1),
            ("--requests 2 --every 3 --fault stop:r0@8-20 --fault kill:5,14@12", [], 0),
            # two nodes cut off for good hold the request on; the others' are held to it, and the oracle, which
            # sees what the two hold, says it
            ("--fault cut:5,6|0-4,7-21,r0@after-token#2", ["problems"], 0),
        ):
            with self.subTest(arguments), tempfile.TemporaryDirectory() as d:
                events, r = simulated(f"{SMALL} {arguments}", d)
                self.assertEqual(r.returncode, 1 if broken else 0, r.stdout[-2000:] + r.stderr[-2000:])
                run = record.read(events)
                rules = {found.name: found for found in verdict.verdict(run)}
                self.assertEqual([name for name, found in rules.items() if found.state == BROKEN], broken)
                self.assertEqual(verdict.passed(run), run.end["ok"] == "1")
                # every rule but the last is of the record alone, and none is left unknown
                self.assertEqual([name for name, found in rules.items() if found.state == UNKNOWN], [])
                count, for_others = verdict.count_rollbacks(run.lines)
                self.assertEqual((count, len(for_others)), (run.end["taken_back"], run.end["taken_back_for_others"]))
                self.assertEqual(rules["answers"].count, run.run["requests"])
                self.assertEqual(rules["recoveries"].count, timed)

    def test_what_the_oracle_finds_the_record_finds_too(self):
        """A shard whose nodes hang stalls its request. No shard is without a node, so the record has no recovery
        to time: the oracle says the stall, and the record that the request did not end."""
        for arguments, kinds in (
            ("--fault hang:4,13@10 --seconds 120", {"recoveries": OK, "finished": BROKEN, "problems": BROKEN}),
        ):
            with self.subTest(arguments), tempfile.TemporaryDirectory() as d:
                events, r = simulated(f"{SMALL} {arguments}", d)
                run = record.read(events)
                rules = {found.name: found.state for found in verdict.verdict(run)}
                self.assertEqual({name: rules[name] for name in kinds}, kinds)
                self.assertEqual((verdict.passed(run), run.end["ok"]), (False, "0"))

    def test_a_file_of_several_runs_is_read_run_by_run(self):
        with tempfile.TemporaryDirectory() as d:
            events, r = simulated("--random 3 --first 3000 --each", d)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
            runs = record.runs_of(events)
            self.assertEqual([run.run["seed"] for run in runs], [3000, 3001, 3002])
            for run in runs:
                self.assertEqual(run.lines[0].kind, "run")
                self.assertEqual(verdict.passed(run), run.end["ok"] == "1", run.run["faults"])
            with self.assertRaisesRegex(ValueError, "holds several runs"):
                record.read(events)
            # the table of the batch's recoveries: the parts the oracle timed, and each run's copies
            found = parts.table_of(d, 1)
            self.assertEqual(len(found["copies"]), 3)
            self.assertEqual(sum(len(found[name]) for name in parts.TIMED), sum(len(run.parts) for run in runs))
            unjudged = sum((Counter(run.unjudged) for run in runs), Counter())
            self.assertGreater(unjudged.total(), 0)
            self.assertEqual(parts.unjudged_of(d, 1), unjudged)
            said = list(parts.lines_of(found, found))
            self.assertEqual(len(said), 1 + len(parts.ROWS))
            self.assertTrue(said[-1].startswith("stalled "))
            # a part due an average is not as due once the median of enough of them is over; one due a bound never
            self.assertEqual(parts.not_as_due(found), [])
            late = [(1.2, 0.0, "a", 1)] * parts.MIN_COUNT
            self.assertEqual(parts.not_as_due({"pulled": late[1:], "replaced": late}), [])
            self.assertRegex(
                parts.not_as_due({"pulled": late})[0], r"^NOT AS DUE  pulled: the median of 10 is 1\.200, 1\.05 at"
            )
            self.assertEqual(parts.not_as_due({"pulled": [(0.9, 0.0, "a", 1)] * 6 + late[:5]}), [])
            self.assertRegex(said[0], r"^times due +runs +median +9 in 10 +most   the base: +runs .* the most$")
            self.assertRegex(
                said[-2],
                r"^copies +3 +\d\.\d{3} +\d\.\d{3} +\d\.\d{3} +3 .* at \d+\.\d{3} s of run, "
                r"seed 300\d$",
            )


if __name__ == "__main__":
    unittest.main()
