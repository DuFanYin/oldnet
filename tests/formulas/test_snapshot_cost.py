"""What snapshots of the KV cache cost and save (formulas/snapshot_cost.py), against what the simulator goes by and
against itself."""

import random
import re
import unittest

from formulas import churn_drawn, facts, link, log, recovery, replay, shard_lost, snapshot, snapshot_cost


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
            # what does not fall: the partial sums and the logs, as many an epoch as it has steps
            partials = snapshot_cost.partial_sums(c) * link.sent_bytes(snapshot_cost.partial_bytes())
            each_step = partials + snapshot_cost.log_sent_bytes(c)
            floor = each_step / (link.uplink_bps() / 8) / 6.54
            self.assertGreater(shares[-1], floor)
        self.assertGreater(snapshot_cost.upkeep(32, 128, 2048)[1], snapshot_cost.upkeep(8, 128, 2048)[1])
        within = snapshot_cost.least_epoch(8, 0.05, 2048)
        self.assertAlmostEqual(snapshot_cost.upkeep(8, within, 2048)[1], 0.05)

    def test_an_epochs_upkeep_beside_the_tokens(self):
        mean, least, most = snapshot_cost.boundary_s(32, 32, 50, logs=False)
        self.assertLess(least, mean)
        self.assertLess(mean, most)
        self.assertAlmostEqual(most, snapshot_cost.upkeep(32, 32, 50, "stage0", logs=False)[-1] * 32 * 6.53, places=2)
        # measured, 640 nodes, the first boundary, seconds more: without the logs of the stages beside, and with them
        for epoch, logs, measured in ((128, False, 5.65), (32, False, 2.37), (32, True, 2.60)):
            with self.subTest(epoch=epoch, logs=logs):
                reckoned = snapshot_cost.boundary_s(32, epoch, 18 + epoch, logs)[0]
                self.assertLess(abs(reckoned - measured), 0.1 * measured)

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

    def test_without_the_log_the_stop_grows_with_the_steps_made(self):
        # simulated as nodes did not keep the logs of the stages beside, 4 stages of 6, the shard's nodes lost after 200
        # and after 1096 steps, seconds to the next token: 15.8 and 15.9 where the next comes from the stage itself,
        # 17.2 and 30.0 where from one two stages off
        own, other = ([snapshot_cost.stop_s(n, 128, without_log=x) for n in (200, 1096)] for x in (False, True))
        self.assertAlmostEqual(own[0], own[1], delta=0.1)
        self.assertAlmostEqual(other[0] - own[0], 17.2 - 15.8, delta=0.5)
        self.assertAlmostEqual(other[1] - own[1], 30.0 - 15.9, delta=0.5)
        # as long as the log is filled within the load, by what the storage writes; then by the filling itself
        written = log.on_storage_s(replay.filled_values(1, installs=True))
        filled = replay.backfill_s(1, 1, 15, installs=True)
        later = snapshot_cost.installed_later_s
        self.assertAlmostEqual(later(200) - later(100), 100 * written)
        self.assertAlmostEqual(later(2000) - later(1900), 100 * filled)
        self.assertAlmostEqual(filled, 0.0168, delta=0.001)  # simulated, as nothing took turns with it: 1023 steps

    def test_a_wiped_node_sent_to_a_shard_as_it_takes_the_log_installs_later_by_no_more(self):
        """measured, 4 stages of 2, 3 all-reduces a step, the snapshot after 256 steps: from where it is sent there, so
        many seconds after the wipe, to the snapshot installed, without the logs kept and with them"""
        measured = {6: (3.84, 3.96), 10: (4.29, 4.62), 14: (4.23, 4.12), 18: (4.19, 4.00), 22: (4.12, 3.51)}
        measured |= {25: (4.18, 1.91), 28: (4.04, 2.05), 31: (4.19, 1.81), 34: (4.32, 0.38), 38: (4.13, 0.35)}
        later = {at: kept - without for at, (without, kept) in measured.items()}
        self.assertLess(max(later.values()), snapshot_cost.wiped_later_s(256))
        longer = [at for at in later if later[at] > 0]
        small = [snapshot_cost.partial_bytes()] * 5  # its values of a step
        self.assertLess(max(longer) - min(longer), snapshot_cost.wiped_window_s(256, small))
        # what it takes without the logs is the filling; measured as no circle asked past where it stopped
        self.assertAlmostEqual(4.25, 256 * replay.backfill_s(1, 1, 15, installs=True), delta=0.15)

    def test_half_of_those_that_store_a_shard_are_of_another_stage(self):
        cluster, drawn = recovery.Cluster(5), []
        for r in recovery.cell(cluster, 0.65, 100):
            drawn += [q // cluster.P != n % cluster.S // cluster.P for q, n in r["goes"].items() if q not in r["pulls"]]
        self.assertAlmostEqual(sum(drawn) / len(drawn), snapshot_cost.from_another_stage(32), delta=0.03)
        self.assertEqual(snapshot_cost.from_another_stage(16), 0)

    def test_the_log_of_a_stage_beside_costs_as_much_of_it_as_a_step_has(self):
        self.assertEqual({c: set(snapshot_cost.stages_beside(c)) for c in (8, 16, 32)}, {8: {0}, 16: {0}, 32: {1}})
        for c in (8, 16):  # shards of one stage alone: nothing to keep
            self.assertEqual(snapshot_cost.logs_cost_s(c, 128, 2048), 0)
        # a stage above or below: of either the node has one value of a step, the output that passes between them
        handed = facts.profile()["handed_bytes"]
        self.assertEqual(sum(snapshot_cost.kept_values()), sum(log.inputs(1)))
        self.assertEqual(sum(replay.filled_values(1, installs=True)) - sum(snapshot_cost.kept_values()), handed)
        # as many a step, whatever the epoch
        for E in (32, 256):
            of_uplink = [snapshot_cost.upkeep(32, E, 9, logs=logs)[1] for logs in (True, False)]
            self.assertAlmostEqual(of_uplink[0] - of_uplink[1], snapshot_cost.logs_uplink(32))

    def test_a_real_run_filled_its_log_as_fast_as_the_links_carry_it(self):
        """10 nodes, 2 stages of 2 shards of the whole model: 39 sums of 8 KB a step, 3 nodes of the stage giving at 20
        Mbit each; measured, of two runs: 18.9 and 17.9 steps a second"""
        step_s = 39 * 8 * link.sent_bytes(8192) / (3 * 20e6)
        self.assertGreater(step_s, (link.tick_s() / 2 + link.value_s(8192)) / link.MAX_PROVIDERS)
        self.assertAlmostEqual(1 / step_s, (18.9 + 17.9) / 2, delta=0.9)

    def test_the_draws_fill_the_log_of_who_pulls_the_shard_alone(self):
        """a shard's two nodes gone at step 1000: the one stop of the request is as reckoned"""
        cluster, t = recovery.Cluster(2), 6.5
        stops: dict[bool, float] = {}
        for x in range(cluster.S):
            gone = [(1000 * t, n, 1e9) for n in (x, x + cluster.S)]
            args = cluster, t, range(cluster.N), gone, 1100, random.Random(x), 2e4
            r = churn_drawn.Run(*args, snapshot=128)
            (n,) = r.on[x]
            stops.setdefault(n % cluster.S // cluster.P != x // cluster.P, r.longest)
            if len(stops) == 2:
                break
        self.assertAlmostEqual(stops[True], stops[False], delta=0.3)
        # 2 shards a node, one node of the 4 that store the shard left, and alone on its own: another comes and pulls
        cluster = recovery.Cluster(2, 2)
        gone = [(1000 * t, n, 1e9) for n in (0, cluster.S, cluster.S + 1)]
        r = churn_drawn.Run(cluster, t, range(cluster.N), gone, 1100, random.Random(1), 2e4, snapshot=128)
        later = link.pull_s(1) + snapshot_cost.installed_later_s(896)
        self.assertAlmostEqual(r.longest - stops[False], later, delta=0.6)


if __name__ == "__main__":
    unittest.main()
