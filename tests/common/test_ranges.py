"""common.ranges: lists of CPUs or nodes, read and written.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import random
import unittest

from common.ranges import fmt_list, parse_list


class Ranges(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(parse_list("0-3,7"), [0, 1, 2, 3, 7])
        self.assertEqual(fmt_list([7, 0, 2, 1, 3]), "0-3,7")
        self.assertEqual(fmt_list([]), "")
        self.assertEqual(parse_list(""), [])
        self.assertEqual(parse_list("0-7,32-39\n"), [*range(8), *range(32, 40)])
        for bad in ("a", "1-", "1-2-3"):
            with self.assertRaises(ValueError):
                parse_list(bad)

    def test_round_trip(self):
        rnd = random.Random(1)
        for _ in range(200):
            xs = sorted(rnd.sample(range(600), rnd.randint(1, 60)))
            self.assertEqual(parse_list(fmt_list(xs)), xs)
            text = fmt_list(xs)
            self.assertEqual(fmt_list(parse_list(text)), text)


if __name__ == "__main__":
    unittest.main()
