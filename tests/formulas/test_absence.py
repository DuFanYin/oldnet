"""A requester that is there forgotten for its words lost: the formula (formulas/absence.py) against the rule itself,
every way the datagrams may be lost gone through."""

import itertools
import math
import unittest

from formulas import absence, link


def forgotten(came, answered, m):
    """Whether a node forgets a requester that says word i at i, all of a refresh interval, a timeout of m of them, by
    the node's rule (PeerRecords::start_timeout, has_timed_out, record_datagram;
    Membership::forget_timed_out_requesters). came[i]: word i came, word 0 did. answered[i]: the node's answer to it
    came back. Word 0 echoes the answer to the one before, at -1."""
    echo, asked, has = -1.0, None, -1.0  # echo: the last stamp echoed. has: the last the requester has
    looks = [m - 1.5 + j * 1.001 for j in range(m + 2)]  # the node looks once a period, a little late each time
    word = 1
    if answered[0]:
        has = 0.0
    for look in looks:
        while word < len(came) and word < look:
            if came[word]:
                echo = max(echo, has)
                if asked is not None and has >= asked:
                    asked = None
                if answered[word]:
                    has = float(word)
            word += 1
        if asked is None and look > echo + m:
            asked = look
        if asked is not None and look > asked + m:
            return True
    return False


class ForgottenOdds(unittest.TestCase):
    def test_every_loss(self):
        for m in (2, 3, 4):
            n = 2 * m  # the words said until the node looks last
            for p in (0.3, 0.001):
                odds = 0.0
                for lost in itertools.product((False, True), repeat=2 * n - 2):
                    came, answered = (True, *(not x for x in lost[: n - 1])), [not x for x in lost[n - 1 :]] + [False]
                    if forgotten(came, answered, m):
                        odds += p ** sum(lost) * (1 - p) ** (len(lost) - sum(lost))
                with self.subTest(m=m, p=p):
                    self.assertAlmostEqual(odds / absence.forgotten_odds(p, m), 1, places=9)

    def test_more_words_fewer_forgotten(self):
        odds = [absence.forgotten_odds(0.01, m) for m in (2, 3, 4, 5)]
        self.assertEqual(odds, sorted(odds, reverse=True))


class SilenceBound(unittest.TestCase):
    """What the timeout has to cover for a node cut off for less than a silence, as more nodes are destroyed."""

    def test_none_destroyed_is_within_the_least_timeout(self):
        self.assertLessEqual(absence.silence_bound_s(1600), absence.min_failure_timeout_s(1600))

    def test_the_most_destroyed_is_the_last_that_the_timeout_covers(self):
        F, N, S = 4.0, 1600, 320
        most = absence.max_killed_within(F, N, S)
        self.assertLess(most, N - S)
        self.assertLessEqual(absence.silence_bound_s(N, most), F)
        self.assertGreater(absence.silence_bound_s(N, most + 1), F)

    def test_the_covering_timeout_covers_both_bounds_down_to_a_node_a_shard(self):
        N, S = 1600, 320
        covering = absence.timeout_covering_s(N, S)
        self.assertEqual(absence.max_killed_within(covering, N, S), N - S)
        self.assertEqual(absence.max_killed_within(covering, N, S, absence.margin_bound_s), N - S)
        self.assertLess(absence.max_killed_within(covering - 0.01, N, S, absence.margin_bound_s), N - S)


class LatestWord(unittest.TestCase):
    """How far a word has come so many gossip rounds on, and what follows of it."""

    def test_a_word_comes_to_all_in_about_the_rounds_of_the_closed_form(self):
        # The closed form of told(N) is the recursion's: fewer than one node of N lacks the word within a round or two
        # of (log3 N + ln ln N) rounds.
        p = link.settings()["loss"]
        for N in (320, 640, 1600, 6400):
            closed = math.log(N, 3) + math.log(math.log(N))
            rounds = next(r for r in range(64) if absence.unheard_share(N, r, p) * N < 1)
            self.assertLess(abs(rounds - closed), 2, (N, rounds, closed))

    def test_the_unheard_share_falls_by_the_loss_a_round_at_the_least_once_few_lack_the_word(self):
        p = 0.05
        q = 1 - (1 - p) ** 2
        for r in range(12, 20):
            before, after = absence.unheard_share(1600, r, p), absence.unheard_share(1600, r + 1, p)
            self.assertLess(after, before * (q + before))
            self.assertGreater(after, before * q * math.exp(-1))

    def test_many_destroyed_more_taken_as_failed_and_more_that_hear_nothing(self):
        # A few destroyed leave a smaller group, which a word crosses in fewer rounds while a round is hardly longer: a
        # pair's odds are not least with none destroyed. Three in four and four in five destroyed, a round is so much
        # longer that they are far above.
        N, F = 1600, 4.0
        self.assertLess(absence.misjudged_odds(F, N), absence.misjudged_odds(F, N, 1200))
        self.assertLess(absence.misjudged_odds(F, N, 1200), absence.misjudged_odds(F, N, 1280))
        for killed in range(0, 1280, 160):
            self.assertLess(absence.hears_nothing_odds(N, killed), absence.hears_nothing_odds(N, killed + 160))
        most = absence.max_killed_misjudged_rarely(F, N, 320)
        self.assertLess(absence.misjudged_an_hour(F, N, most), 1)
        self.assertGreaterEqual(absence.misjudged_an_hour(F, N, most + 1), 1)


if __name__ == "__main__":
    unittest.main()
