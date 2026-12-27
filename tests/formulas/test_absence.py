"""A requester that is there forgotten for its words lost: the formula (formulas/absence.py) against the rule itself,
every way the datagrams may be lost gone through."""

import itertools
import unittest

from formulas import absence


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


if __name__ == "__main__":
    unittest.main()
