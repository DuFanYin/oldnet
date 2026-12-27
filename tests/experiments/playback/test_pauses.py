"""experiments.playback.pauses: a long wait between two tokens, and what happened within it."""
import io
import unittest

from experiments.playback import pauses

EVENTS = ([{"t": float(n), "e": "token", "n": n} for n in (1, 2, 3)]
          + [{"t": 3.5, "e": "off", "node": 4}, {"t": 3.5, "e": "off", "node": 5},
             {"t": 5.0, "e": "on", "node": 1}, {"t": 5.1, "e": "assigned", "node": 1, "shard": 1, "was": -1},
             {"t": 6.0, "e": "assigned", "node": 2, "shard": 1, "was": 0},
             {"t": 6.2, "e": "assigned", "node": 3, "shard": 2, "was": 0}]
          + [{"t": 10.0, "e": "token", "n": 4}, {"t": 11.0, "e": "token", "n": 5}])


class Pauses(unittest.TestCase):
    def test_a_wait_longer_than_usual_is_a_pause_and_the_usual_ones_are_not(self):
        usual, found = pauses.pauses(EVENTS)
        self.assertEqual(usual, 1.0)
        self.assertEqual([(p["after"], p["start"], p["end"]) for p in found], [(3, 3.0, 10.0)])

    def test_its_marks_are_what_happened_within_it_each_kind_once_in_the_order_of_time(self):
        _, (p,) = pauses.pauses(EVENTS)
        self.assertEqual([(m["kind"], m["t"], m["until"], m["count"]) for m in p["marks"]],
                         [("off", 3.5, 3.5, 2), ("on", 5.0, 5.0, 1), ("assigned", 6.0, 6.2, 2)])

    def test_the_lines_times_since_the_line_before_add_up_to_the_pause(self):
        out = io.StringIO()
        pauses.table(*pauses.pauses(EVENTS), out)
        lines = [ln.split() for ln in out.getvalue().splitlines() if ln.startswith("  ")]
        since = [float(w[1]) for w in lines if w[1][0] in "+-"]
        self.assertAlmostEqual(sum(since), 7.0)

    def test_a_run_of_one_token_has_no_wait(self):
        self.assertEqual(pauses.pauses(EVENTS[:1]), (None, []))


if __name__ == "__main__":
    unittest.main()
