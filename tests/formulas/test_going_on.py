"""What a token takes with shards served in turn, after the last weights are in, and in other ways of going on, each
where it has to agree with what is reckoned already; and what is sent."""

import unittest

from formulas import churn, facts, link, resumed, rotation, shard_lost, token_only, token_time, traffic
from formulas.churn_drawn import HOUR


class Rotation(unittest.TestCase):
    def test_one_shard_a_node_is_a_token(self):
        self.assertAlmostEqual(rotation.period_s(rotation.far_apart(1)), token_time.decode_s())

    def test_far_apart_is_the_longer_way_round(self):
        G, t, reads = facts.layout()[0], token_time.decode_s(), rotation.reads_s()
        for m in (2, 4, 5):
            most = max(sum(reads[g] + t / G for g in stages) for stages in rotation.far_apart(m))
            self.assertAlmostEqual(rotation.period_s(rotation.far_apart(m)), max(t, most), places=1)

    def test_far_apart_is_the_soonest(self):
        self.assertLess(rotation.period_s(rotation.far_apart(2)), rotation.period_s(rotation.neighbours(2)))
        self.assertLess(rotation.period_s(rotation.neighbours(2)), rotation.one_stage_s(2))


class Resumed(unittest.TestCase):
    def test_one_shard_as_reckoned_before(self):
        t, ready = token_time.decode_s(), 9.3
        for g in (0, 7, 19):
            for at in (0.1, 3.0, 6.4):
                later = shard_lost.later_s(g, at, ready, 18, 100)[0]
                with self.subTest(g=g, at=at):
                    self.assertAlmostEqual(resumed.next_token_s(at, {g * 16 + 3: ready}, 18, 100) - (t - at), later)

    def test_shards_replay_at_once(self):
        one = resumed.next_token_s(0.0, {40: 9.0}, 18, 500)
        self.assertEqual(resumed.next_token_s(0.0, {40: 9.0, 41: 9.0, 42: 5.0}, 18, 500), one)


class TokenOnly(unittest.TestCase):
    def test_the_log_is_the_closed_form(self):
        cell = (5, 1200, 10 * HOUR, HOUR / 2, token_time.decode_s())
        self.assertEqual(churn.pace_of(*cell, 512, *token_only.ways()["log"]), churn.closed(*cell, 512))

    def test_chunks_and_a_snapshot_are_faster(self):
        cell, ways = (5, 1200, 10 * HOUR, HOUR / 2, token_time.decode_s()), token_only.ways()
        pace = {name: churn.pace_of(*cell, 2048, *way)[-1] for name, way in ways.items()}
        self.assertGreater(pace["log_chunks"], pace["log"])
        self.assertGreater(churn.closed(*cell, 2048, 128)[-1], pace["log"])
        self.assertGreater(pace["tokens"], pace["tokens_steps"])


class Traffic(unittest.TestCase):
    def test_a_middle_stage_is_the_uplink_in_use(self):
        inputs = token_time.target()
        for tokens in (1, 8):
            sent = token_time.step_sent_bytes(inputs, 1, tokens)
            self.assertAlmostEqual(inputs.uplink_ms(sent), token_time.step_uplink_ms(inputs, tokens))

    def test_who_fills_a_log(self):
        # node 21 is of stage 1: to a shard there it brings the log, to one of stage 2 it does not
        self.assertEqual(traffic.moved_bytes({20: 21}, [], 100), (0, 0))
        self.assertEqual(traffic.moved_bytes({40: 21}, [], 100), (0, traffic.filled_bytes(2, 100)))
        self.assertGreater(traffic.moved_bytes({40: 21}, [40], 0)[0], link.wire_bytes(9e7))


class PromptChunks(unittest.TestCase):
    """A step of several tokens by stage, and the first token of a prompt."""

    def test_a_tokens_stages_add_up_to_its_terms(self):
        # ... but the token's way back to stage 0 and the parities' work, which the stages leave out.
        token = token_time.Token(token_time.target(), token_time.NAMES)
        terms = token.terms()
        whole = sum(t.ms for name, t in terms.items() if name not in ("token", "parity"))
        self.assertAlmostEqual(sum(own + handoff for own, handoff in token.stages()), whole, places=6)

    def test_one_chunk_alone_is_its_stages_one_after_the_other(self):
        stages = token_time.Token(token_time.target(tokens=8), token_time.NAMES).stages()
        alone = sum(own + handoff for own, handoff in stages) / 1e3
        for hands_on_first in (False, True):
            self.assertAlmostEqual(token_time.first_token_s(8, 8, hands_on_first), alone, places=9)

    def test_each_chunk_more_adds_between_the_longest_own_step_and_the_longest_step_handed_on(self):
        stages = token_time.Token(token_time.target(tokens=8), token_time.NAMES).stages(False)
        own_most, step_most = max(a for a, _ in stages) / 1e3, max(a + b for a, b in stages) / 1e3
        for hands_on_first, a_chunk in ((False, own_most), (True, step_most)):
            more = token_time.first_token_s(256, 8, hands_on_first) - token_time.first_token_s(248, 8, hands_on_first)
            self.assertAlmostEqual(more, a_chunk, places=6)

    def test_the_measured_first_tokens_are_within_the_range_and_the_requests_way_in(self):
        # The request's way to the nodes is not in the formula: what a prompt of one chunk takes over it, here.
        way_in = token_time.MEASURED_FIRST_S[8] - token_time.first_token_s(8, 8, True)
        self.assertTrue(0 < way_in < 1.1, way_in)
        for prompt, measured in token_time.MEASURED_FIRST_S.items():
            least, most = (token_time.first_token_s(prompt, 8, x) for x in (False, True))
            self.assertLess(least - 0.01, measured - way_in, prompt)
            self.assertLess(measured - way_in, most + 0.06, prompt)


class LossInRuns(unittest.TestCase):
    """The datagrams lost on a link come in runs."""

    def test_runs_of_one_are_each_lost_on_its_own(self):
        for pieces in (1, 10, 37):
            m, p = pieces + 1, 0.01
            alone = 1 - (1 - p) ** m - m * p * (1 - p) ** (m - 1)
            self.assertAlmostEqual(token_time.two_lost(pieces, p, 1.0), alone, places=15)

    def test_runs_are_worse_for_a_parity_and_longer_ones_make_a_longer_token(self):
        # With the same share lost, runs of two are the worst for a run of pieces and its parity: longer ones are fewer.
        self.assertLess(token_time.two_lost(10, 0.01, 1), token_time.two_lost(10, 0.01, 4))
        self.assertLess(token_time.two_lost(10, 0.01, 4), token_time.two_lost(10, 0.01, 2))
        lost = [token_time.token(token_time.target(loss=0.01, burst=b), token_time.NAMES)["loss"].ms for b in (1, 2, 4)]
        self.assertLess(lost[0], lost[1])
        self.assertLess(lost[1], lost[2])
        # ... yet less than with no parity: a run seldom reaches from a slice to its copy, a round later
        none = [x for x in token_time.NAMES if x != "parity"]
        self.assertLess(lost[2], token_time.token(token_time.target(loss=0.01), none)["loss"].ms)


if __name__ == "__main__":
    unittest.main()
