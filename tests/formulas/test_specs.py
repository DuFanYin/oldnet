"""The sections reckon for another specification (facts.using), and for the research's again after it."""

import unittest

from formulas import facts, link, memory, other_spec, stored_shards, token_time


class Specs(unittest.TestCase):
    def test_the_research_said_as_another_is_the_same(self):
        t = token_time.total_s(token_time.token(token_time.target(), token_time.NAMES))
        peak = facts.plan(k=2).heaviest()["peak"]
        said = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in facts.device().items())
        with facts.using(facts.Spec(facts.RESEARCH.profile, facts.RESEARCH.data, said)):
            self.assertAlmostEqual(token_time.decode_s(), t)  # by the formula: measured is the research's own
            self.assertEqual(facts.plan(k=2).heaviest()["peak"], peak)
        self.assertEqual(token_time.decode_s(), token_time.MEASURED_DEFAULT_S)

    def test_a_link_of_twice_the_rate(self):
        slow = link.pull_s(1)
        fast = dict(facts.device()) | {"link_up_mbit": 40.0}
        said = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in fast.items())
        with facts.using(facts.Spec(facts.RESEARCH.profile, facts.RESEARCH.data, said)):
            self.assertAlmostEqual(link.pull_s(1), slow / 2)
            self.assertEqual(facts.plan().settings["up_mbit"], 40)
        self.assertEqual(link.pull_s(1), slow)

    def test_a_large_model_on_larger_boxes(self):
        self.assertAlmostEqual(other_spec.MODEL.parameters() / 1e9, 671, delta=1)
        with facts.using(other_spec.chosen()):
            S, held = facts.layout()[2], sum(s["weights"] for s in facts.plan().stages) * facts.layout()[1]
            self.assertAlmostEqual(held / 1e9, 402, delta=3)  # all of the model but its table
            self.assertLessEqual(facts.plan().heaviest()["peak"], other_spec.BOX.memory_mib * memory.MIB)
            self.assertAlmostEqual(stored_shards.handed_out(S, 8)[0] / 8 / held, 1, places=2)


if __name__ == "__main__":
    unittest.main()
