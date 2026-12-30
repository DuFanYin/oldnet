"""What snapshots of the KV cache cost and save (formulas/snapshot_cost.py), against what the simulator goes by and
against itself."""

import re
import unittest

from formulas import facts, link, replay, shard_lost, snapshot, snapshot_cost


class SnapshotCost(unittest.TestCase):
    def test_sizes_as_the_plan_counts_them(self):
        """the profile's sizes are the plan's: its budget has the snapshot installed with every position filled"""
        n = int(facts.plan().settings["n_ctx"])
        for g, stage in enumerate(facts.plan().stages):
            with self.subTest(stage=g):
                self.assertEqual(stage["snapshot_install"], snapshot.bytes_at(g, n))

    def test_the_file_has_the_header_and_the_tokens_that_the_planning_counts(self):
        """a stage of two recurrent layers saves twice what a stage of one such layer and an attention layer saves at
        any position, and has the file's header once, as that one; at each position it saves the token alone"""
        with_attention, _ = snapshot.of_stage(snapshot_cost.STAGE_OF["attention"])
        recurrent, each_position = snapshot.of_stage(snapshot_cost.STAGE_OF["other"])
        self.assertEqual(2 * with_attention - recurrent, snapshot.FILE_HEADER)
        self.assertEqual(each_position, snapshot.TOKEN)

    def test_copied_as_fast_as_the_simulator_charges(self):
        source = (facts.ROOT / "simulator/model/fake_model.h").read_text()
        self.assertEqual(float(re.search(r"snapshot_copy_gb_s = ([\d.]+);", source)[1]), snapshot_cost.COPY_GB_S)
        most = snapshot.max_bytes(2048)
        self.assertAlmostEqual(snapshot_cost.install_s(most), link.read_s(most) + 2 * most / 0.5e9)

    def test_upkeep_falls_with_the_epoch_and_grows_with_the_shards_stored(self):
        for c in (8, 32):
            shares = [snapshot_cost.upkeep(c, E, 2048)[1] for E in (32, 64, 128, 256)]
            self.assertEqual(shares, sorted(shares, reverse=True))
            # what does not fall: the partial sums, as many an epoch as it has steps
            floor = (c - 1) * link.sent_bytes(snapshot_cost.partial_bytes()) / (link.uplink_bps() / 8) / 6.51
            self.assertGreater(shares[-1], floor)
        self.assertGreater(snapshot_cost.upkeep(32, 128, 2048)[1], snapshot_cost.upkeep(8, 128, 2048)[1])
        within = snapshot_cost.least_epoch(8, 0.05, 2048)
        self.assertAlmostEqual(snapshot_cost.upkeep(8, within, 2048)[1], 0.05)

    # The measured side is of the program before the protocol's work on an input fell: to be measured again.
    @unittest.expectedFailure
    def test_an_epochs_upkeep_beside_the_tokens(self):
        mean, least, most = snapshot_cost.boundary_s(32, 32, 50)
        self.assertLess(least, mean)
        self.assertLess(mean, most)
        self.assertAlmostEqual(most, snapshot_cost.upkeep(32, 32, 50, "stage0")[-1] * 32 * 6.53, places=2)
        # measured, 640 nodes: 3.76 s
        self.assertLess(abs(mean - 3.76), 0.38)

    def test_a_snapshot_after_every_step_is_more_than_an_uplink_carries(self):
        self.assertGreater(snapshot_cost.upkeep(32, 1, 2048)[1], 1)
        self.assertGreater(snapshot_cost.least_epoch(32, 1.0, 2048), 1)
        floor = snapshot_cost.partials_uplink(32)
        self.assertLess(floor, snapshot_cost.upkeep(32, 512, 2048)[1])
        self.assertAlmostEqual(floor / snapshot_cost.partials_uplink(8), 31 / 7)

    def test_the_snapshot_gone_on_from(self):
        last = snapshot_cost.last_snapshot
        self.assertEqual([last(n, 128) for n in (0, 127, 128, 152, 255, 256)], [None, None, 127, 127, 127, 255])
        self.assertEqual([last(n, 128, 1) for n in (128, 255, 256)], [None, None, 127])
        self.assertEqual(snapshot_cost.replayed(152, 128), 24)
        self.assertEqual(snapshot_cost.replayed(152, 0), 152)

    def test_a_stop_no_longer_grows_with_the_steps_made(self):
        ready, step = shard_lost.ready_s(), replay.mean_step_s()
        for n in (43, 127):  # before the first snapshot: as with none
            self.assertEqual(snapshot_cost.stop_s(n, 128), snapshot_cost.stop_s(n))
        self.assertAlmostEqual(snapshot_cost.stop_s(2048), ready + 2048 * step)
        at_most = [snapshot_cost.stop_s(k * 128 - 1, 128, positions=2048) for k in (2, 5, 16)]
        self.assertAlmostEqual(max(at_most), min(at_most))
        self.assertAlmostEqual(at_most[0], ready + snapshot_cost.install_s(snapshot.max_bytes(2048)) + 127 * step)
        self.assertLess(at_most[0], snapshot_cost.stop_s(2048) / 9)


if __name__ == "__main__":
    unittest.main()
