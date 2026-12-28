"""The two bounds on how many may be killed (formulas/survival.py), against every kill set of small layouts."""

import itertools
import unittest
from fractions import Fraction

from formulas import facts, survival


def odds(N, S, c, X, in_turn=1):
    """of every way to kill X of N nodes, the share that leaves enough of them and every block's weights"""
    starts = survival.block_starts(S, c)
    block = [b for b in range(len(starts) - 1) for _ in range(starts[b], starts[b + 1])]
    ways = good = 0
    for left in itertools.combinations(range(N), N - X):
        ways += 1
        good += len(left) * in_turn >= S and len({block[n % S] for n in left}) == len(starts) - 1
    return Fraction(good, ways)


class Bounds(unittest.TestCase):
    def test_every_kill_set(self):
        for N, S, c in ((12, 4, 2), (12, 6, 2), (13, 5, 3)):
            for m in (1, 2, 4):
                most = max(X for X in range(N) if odds(N, S, c, X, m) >= Fraction(99, 100))
                with self.subTest(N=N, S=S, c=c, m=m):
                    self.assertEqual(survival.most_killed(N, S, c, m), most)

    def test_one_in_turn_is_what_the_program_says(self):
        for c in (3, 5, 8, 32):
            self.assertEqual(survival.most_killed(640, 320, c), facts.max_killed(640, c, 0.99))

    def test_none_pulled(self):
        # two blocks of two shards, six nodes each: none is pulled when each keeps two
        kept = [
            sum(n % 4 < 2 for n in left) in range(2, 5)
            for left in itertools.combinations(range(12), 6)
            if 0 < sum(n % 4 < 2 for n in left) < 6
        ]
        self.assertAlmostEqual(survival.none_pulled(12, 4, 2, 6), sum(kept) / len(kept))


if __name__ == "__main__":
    unittest.main()
