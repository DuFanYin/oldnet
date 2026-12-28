"""What follows of the shards a node stores (formulas/stored_shards.py), against the plan and against the layout gone
through node by node."""

import re
import unittest

from formulas import facts, stored_shards, survival


class StoredShards(unittest.TestCase):
    def test_tables_grow_as_the_plan_says(self):
        for k in (1, 3, 5):
            at = {c: facts.plan(k=k, shards_per_node=c).heaviest()["nodes"] for c in (5, 8, 16, 32)}
            for c in (5, 16, 32):
                with self.subTest(k=k, c=c):
                    more = stored_shards.tables_bytes(320 * k, c) - stored_shards.tables_bytes(320 * k, 8)
                    self.assertEqual(at[c] - at[8], more)

    def test_fullest_storage_as_the_plan_says(self):
        for c in (8, 32):
            text = facts.program("plan", facts.RESEARCH.data, "--shards-per-node", c)
            said = re.search(r"storage: node \d+ holds the most, ([\d.]+) GB", text)[1]
            self.assertEqual(f"{sum(stored_shards.fullest(c)) / 1e9:.2f}", said)

    def test_handed_out_node_by_node(self):
        stages, N = facts.plan().stages, 640
        for c in (8, 12, 32):
            starts = survival.block_starts(320, c)
            weights = tables = 0
            for n in range(N):
                b = next(b for b in range(len(starts)) if starts[b + 1] > n % 320)
                shards = range(starts[b], starts[b + 1])
                weights += sum(stages[q // 16]["weights"] for q in shards)
                tables += sum(stages[g]["tables"] for g in {q // 16 for q in shards})
            with self.subTest(c=c):
                self.assertEqual(stored_shards.handed_out(N, c)[:2], (weights, tables))

    def test_more_stored_fewer_pulled(self):
        share = [stored_shards.pulls(5, 1200, c)[0] for c in (8, 16, 32)]
        self.assertEqual(share, sorted(share, reverse=True))


if __name__ == "__main__":
    unittest.main()
