"""What a token takes with shards served in turn, after the last weights are in, and in other ways of going on, each
where it has to agree with what is reckoned already; and what is sent."""

import unittest

from formulas import churn, facts, link, log, recovery, resumed, rotation, shard_lost, token_only, token_time, traffic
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
            for at in (0.1, 2.4, 3.0, 6.4):  # stage 0, 7, 9, 19 under way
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

    def test_snapshots_in_a_nodes_own_storage_alone_help_a_node_back_only(self):
        cell = (2, 0, 2 * HOUR, HOUR / 12, token_time.decode_s())
        none, own, copied = (churn.closed(*cell, 2048, e, c)[-1] for e, c in ((0, True), (128, False), (128, True)))
        self.assertLess(none, own)
        self.assertLess(own, (none + copied) / 2)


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
        # ... but the token's way back to stage 0, which the stages leave out.
        token = token_time.Token(token_time.target(), token_time.NAMES)
        whole = sum(t.ms for name, t in token.terms().items() if name != "token")
        self.assertAlmostEqual(sum(own + handoff for own, handoff in token.stages()), whole, places=6)

    def test_the_lost_datagrams_of_the_stages_are_the_tokens(self):
        for tokens in (1, 8):
            token = token_time.Token(token_time.target(tokens=tokens, loss=0.001), token_time.NAMES)
            by_stage = sum(token.loss_of(g) for g in range(facts.layout()[0]))
            self.assertAlmostEqual(by_stage, token.terms()["loss"].ms, places=6)

    def test_one_chunk_alone_is_the_requests_way_in_and_its_stages_one_after_the_other(self):
        stages = token_time.Token(token_time.target(tokens=8), token_time.NAMES).stages()
        alone = token_time.request_in_s() + sum(own + handoff for own, handoff in stages) / 1e3
        for hands_on_first in (False, True):
            self.assertAlmostEqual(token_time.first_token_s(8, 8, hands_on_first), alone, places=9)

    def test_the_request_is_in_after_five_one_way_delays_and_a_node_gone_first_is_asked_until_unresponsive(self):
        device = facts.device()
        ways = 5 * (device["link_delay_ms"] + device["link_jitter_ms"]) / 1e3
        self.assertAlmostEqual(token_time.request_in_s(), ways + device["storage_ms"] / 1e3)
        self.assertAlmostEqual(token_time.request_in_s(2) - token_time.request_in_s(), 2 * link.silent_s())
        self.assertGreaterEqual(link.silent_s(), 4 * link.retry_interval_s())
        self.assertLess(link.silent_s(), 4 * link.retry_interval_s() + link.tick_s())
        self.assertEqual(token_time.gone_first(0.5), 1)

    def test_a_chunks_parts_are_its_stages_after_the_first(self):
        stages = token_time.Token(token_time.target(tokens=8), token_time.NAMES).stages(False)[1:]
        own = sum(step for step, _ in stages) / len(stages)
        self.assertAlmostEqual(sum(token_time.chunk_parts_ms(8)[1:]), own, places=6)
        for reckoned, measured in zip(token_time.chunk_parts_ms(8), token_time.MEASURED_CHUNK_MS, strict=True):
            self.assertLess(abs(reckoned - measured), 5)

    def test_each_chunk_more_adds_between_the_longest_own_step_and_the_longest_step_handed_on(self):
        stages = token_time.Token(token_time.target(tokens=8), token_time.NAMES).stages(False)
        own_most, step_most = max(a for a, _ in stages) / 1e3, max(a + b for a, b in stages) / 1e3
        for hands_on_first, a_chunk in ((False, own_most), (True, step_most)):
            more = token_time.first_token_s(256, 8, hands_on_first) - token_time.first_token_s(248, 8, hands_on_first)
            self.assertAlmostEqual(more, a_chunk, places=6)

    def test_a_first_ask_lost_is_either_datagram_of_any_of_the_stages_nodes_and_a_whole_output_later(self):
        P = facts.layout()[1]
        token = token_time.Token(token_time.target(loss=0.001, tokens=8), token_time.NAMES)
        share, later = token.first_ask_lost()
        self.assertAlmostEqual(share, 1 - 0.999 ** (2 * P))
        self.assertAlmostEqual(later, token.H)
        # 24 seeds a thousandth lost: 17 of 456 steps on a stage had a node more than 100 ms late, 101 ms more then
        self.assertLess(abs(share * later - 17 / 456 * 101), 0.5)
        stages = facts.layout()[0] - 1
        for hands_on_first in (False, True):
            with_loss = token_time.first_token_s(8, 8, hands_on_first, 0.001)
            by_stage = sum(token.loss_of(g) for g in range(stages + 1)) + stages * share * later
            self.assertAlmostEqual(with_loss - token_time.first_token_s(8, 8, hands_on_first), by_stage / 1e3, places=9)

    # The measured side is of the program before the protocol's work on an input fell: to be measured again.
    @unittest.expectedFailure
    def test_a_stage_that_gives_others_all_through_its_step_is_as_measured(self):
        # 1600 nodes, the stage where every node gave its input to the others of its shard all through the step:
        # computing or waiting for the core 16.5 ms more, at its own all-reduces and the handoff 16.0
        drawn_out, handed_ahead = token_time.giving_others_ms(8)
        self.assertLess(abs(drawn_out - 16.5), 3)
        self.assertLess(abs(handed_ahead - 16.0), 1)

    # The measured side is of the program before the protocol's work on an input fell: to be measured again.
    @unittest.expectedFailure
    def test_more_askers_take_the_core_as_measured_and_in_proportion(self):
        P = facts.layout()[1]
        one, half = token_time.after_loss_s(1)[1], token_time.after_loss_s((P - 1) / 2)[1]
        self.assertAlmostEqual(half / one, (P - 1) / 2, delta=0.01)
        # 640 nodes with 160 destroyed: a node of a shard with one node 2.2 ms a stage more, computing
        self.assertLess(abs(half * 1e3 / facts.layout()[0] - 2.2), 0.4)

    # The measured side is of the program before the protocol's work on an input fell: to be measured again.
    @unittest.expectedFailure
    def test_the_measured_first_tokens_are_within_the_range(self):
        for prompt, measured in token_time.MEASURED_FIRST_S.items():
            least, most = (token_time.first_token_s(prompt, 8, x) for x in (False, True))
            self.assertLess(least - 0.06, measured, prompt)
            self.assertLess(measured, most + 0.06, prompt)


class AloneOnItsShard(unittest.TestCase):
    """A prompt after a kill that left shards of unlike numbers of nodes."""

    def test_nothing_is_added_when_every_shard_has_one_node(self):
        self.assertEqual(token_time.first_token_alone_s(150, 8, 1), 0)

    def test_the_further_askers_say_their_asks_again_only_when_the_uplink_has_no_room_for_all(self):
        self.assertEqual(token_time.alone_step_ms(8, 1.5, 19)["asks"], 0)
        # measured at the nodes alone on their shards: 643 taken in more for a step's slices, a step
        self.assertLess(abs(token_time.alone_step_ms(8, 3, 19)["asks"] / 643 - 1), 0.1)

    def test_the_log_is_asked_by_those_the_uplink_leaves_behind(self):
        two, three = (token_time.alone_step_ms(8, mean_nodes, 19) for mean_nodes in (2, 3))
        self.assertLess(two["log_asks"], three["log_asks"] / 2)
        # measured: 70 a step, from the stage's own nodes and the next stage's
        self.assertLess(abs(three["log_asks"] / 70 - 1), 0.1)
        # a prompt of one step leaves nobody behind
        self.assertEqual(token_time.alone_step_ms(8, 3, 1)["log_asks"], 0)

    def test_the_first_token_is_later_by_what_was_measured(self):
        for (mean_nodes, gone), measured in token_time.MEASURED_ALONE_S.items():
            reckoned = token_time.first_token_alone_s(150, 8, mean_nodes, gone)
            self.assertLess(abs(reckoned / measured - 1), 0.1, mean_nodes)


class NodeLostAnotherThere(unittest.TestCase):
    """A node lost whose shard has another: the step under way."""

    def test_the_kept_ask_is_said_again_then_the_node_is_unresponsive_then_another_answers(self):
        T = link.settings()["refresh_interval_ms"] / 1e3
        moved = link.silent_s() + 2 * link.mean_one_way_s()
        self.assertAlmostEqual(shard_lost.mate_lost_s(), T + moved)
        self.assertAlmostEqual(shard_lost.mate_lost_s(1), T / 2 + moved)
        self.assertLess(shard_lost.mate_lost_s(1), shard_lost.mate_lost_s(16))
        self.assertLess(shard_lost.mate_lost_s(16), shard_lost.mate_lost_s())

    def test_a_value_of_an_all_reduce_under_way_is_asked_for_at_once(self):
        self.assertLess(shard_lost.mate_lost_now_s(), shard_lost.mate_lost_s(1))
        # measured, a layout of 3 x 3 with two nodes a shard: 0.512 s
        self.assertLess(abs(shard_lost.mate_lost_now_s() - 0.512), 0.03)

    def test_a_node_lost_at_any_moment_takes_little_of_the_request(self):
        # (a value due within the wait of a loss waits for what is left of it: between the least wait and the most)
        least, most = shard_lost.mate_lost_s() - 1, shard_lost.mate_lost_s()
        a_token = 2 * token_time.decode_s()
        self.assertLess(least**2 / a_token, shard_lost.mate_lost_token_s())
        self.assertLess(shard_lost.mate_lost_token_s(), most**2 / a_token)


class Pulled(unittest.TestCase):
    """A shard's weights pulled of the givers each asker took."""

    def test_askers_apart_are_done_at_once_and_as_the_least(self):
        alone = link.pulled_s([range(5)])[0]
        self.assertEqual(link.pulled_s([range(5), range(5, 10)]), [alone, alone])
        with_parities = link.sent_bytes(link.range_bytes()) / link.wire_bytes(link.range_bytes())
        self.assertAlmostEqual(alone, link.pull_s(5) * with_parities)

    def test_askers_of_the_same_givers_take_as_many_times_as_long(self):
        alone = link.pulled_s([range(5)])[0]
        for askers in (2, 3):
            self.assertAlmostEqual(max(link.pulled_s([range(5)] * askers)), askers * alone)
        first, last = sorted(link.pulled_s([range(5), range(3, 8)]))
        self.assertLess(alone, first)
        self.assertLess(first, 2 * alone)
        self.assertEqual(first, last)  # (the one with givers to itself gets on with them, and so the other)

    def test_a_giver_that_sends_its_own_values_too_gives_less(self):
        self.assertAlmostEqual(link.pulled_s([range(5)], own=0.5)[0], 2 * link.pulled_s([range(5)])[0])

    def test_givers_as_heard_first_are_no_sooner_than_the_least_and_the_measured_ten_are_near(self):
        first, each, last = link.pull_first_heard_s(22, 10, draws=200)
        self.assertLess(first, each)
        self.assertLess(link.pull_s(22, 10), last)
        # measured, 640 nodes, 22 storing a block and there, 10 pulling: 22.41 s each on average, the last 27.19 s
        self.assertLess(abs(each - 22.41), 22.41 * 0.05)
        self.assertLess(abs(last - 27.19), 27.19 * 0.1)

    def test_the_log_filled_while_the_weights_load_is_written_first(self):
        short, long = recovery.filled_written_s(18, 13), recovery.filled_written_s(512, 6)
        self.assertLess(short, long)
        steps = 3 + 13  # (a prompt of 18 in chunks of 8, 8 and 2)
        self.assertGreater(short, steps * len(log.inputs(1)) * facts.device()["storage_ms"] / 1e3)
        # measured over the read: 0.14 s and 1.87 s
        self.assertLess(abs(short - 0.14), 0.02)
        self.assertLess(abs(long - 1.87), 0.05)


class RangeAfterRange(unittest.TestCase):
    def test_a_range_follows_the_one_before_as_the_giver_lets_go_of_ranges(self):
        """With 700 Mbit links, no delay and a storage with no limit a range leaves each third of four ticks, 33.3 ms
        (33.8 ms measured with real processes); at the example's link the uplink sets the pace."""
        tick = link.tick_s()
        self.assertAlmostEqual(link.range_s(700e6, 0, tick, tick), 4 * tick / 3)
        at_the_example = link.range_s(link.uplink_bps(), link.range_read_s(), link.retry_interval_s(), tick)
        self.assertAlmostEqual(at_the_example, link.on_link_s(link.range_bytes()))
        self.assertAlmostEqual(link.pull_s(1), link.on_link_s(link.shard_bytes()))


class RequestTold(unittest.TestCase):
    def test_more_nodes_take_longer_and_all_have_it_within_a_second(self):
        S = facts.layout()[2]
        told = [link.request_told_s(S * k) for k in (1, 2, 5)]
        self.assertEqual(told, sorted(told))
        self.assertLess(told[-1], 1.0)
        self.assertLess(told[-1], link.gossip_spread_s(S * 5))

    def test_the_last_ring_has_it_two_hops_after_one_of_it_was_told(self):
        """A hop: the word, the ask for the request and the request, and the request and its mark written. Where
        the first nodes do not reach every ring within two hops, the rings they reached tell the rest: two more."""
        hop = 3 * link.mean_one_way_s() + 2 * facts.device()["storage_ms"] / 1e3
        S = facts.layout()[2]
        self.assertGreater(link.request_told_s(S), 2 * hop)
        self.assertGreater(link.request_told_s(S * 5), 4 * hop)
        self.assertLess(link.request_told_s(S * 5), 6 * hop)


class LogOfAStep(unittest.TestCase):
    def test_the_plan_keeps_no_less_storage_for_a_token_than_a_step_logs(self):
        """The plan's is a bound: the values a step may hold in memory, each with its overhead, on a stage taken to
        have every one of them."""
        cells = [sum(log.inputs(stage)) + sum(log.produced(stage)) for stage in range(facts.layout()[0])]
        kept = facts.plan().numbers["logs_token_bytes"]
        self.assertGreaterEqual(kept, max(cells))
        self.assertLess(kept, 1.25 * max(cells))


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
