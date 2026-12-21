"""experiments.run's readers of the nodes' and requesters' files: the counts lines, the shards' lines, mem.tsv, a
requester's out file (and an old coordinator's), and a token's time from the counts.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import tempfile
import unittest
from pathlib import Path

from emulator.noise import noise_lines
from experiments.run import MIB
from experiments.run.measure import budget_of, counts_of, counts_time, memory_from_tsv, memory_lines, shard_events
from experiments.run.report import in_flight, step_times, summary_of

NET = ("   227.991 node 0: counts net in_udp=9578 in_bytes=46398024 out_udp=9831 out_bytes=15074956 lost=0 "
       "lost_at_buffer=0")
PROTOCOL = ("   227.991 node 0: counts protocol recomputations=0 moves=0 take_overs=0 datagrams_in=9578 "
            "datagrams_out=9831 bytes_out=15074956 pieces_in=8211 pieces_unused=40")
# an older protocol's, as its runs' logs have it
OLD_PROTOCOL = ("   227.991 node 0: counts protocol pushed=384 pushed_bytes=4588568 pulls=1083 pulled_tokens=1083 "
                "held_most=1204416 chunks_ahead_most=3")
STEPS = ("   227.991 node 0: counts steps decode_steps=63 decode_compute_ns=10448000000 decode_allreduce_ns=3157000000 "
         "decode_cpu_ns=0 decode_late_ns=0 prompt_steps=1 prompt_tokens=7 prompt_compute_ns=277000000 "
         "prompt_allreduce_ns=338000000 prompt_cpu_ns=0 prompt_late_ns=0 graphs_kept=3")


class Counts(unittest.TestCase):
    def test_as_named(self):
        c = counts_of("\n".join([NET, PROTOCOL, STEPS]))
        self.assertEqual(c["out_bytes"], 15074956)
        self.assertEqual((c["pieces_in"], c["pieces_unused"]), (8211, 40))
        self.assertEqual((c["decode_steps"], c["decode_compute_ns"], c["prompt_tokens"]), (63, 10448000000, 7))
        self.assertEqual(list(c)[:2], ["in_udp", "in_bytes"])   # in the order written
        self.assertNotIn("pieces_in", counts_of(STEPS))

    def test_old_names(self):
        # a run's logs from before the counts were renamed: read under today's names
        old = OLD_PROTOCOL.replace("pushed=384", "pushed=384 pushed_rule_l=9 caught_behind=2 pre_most=1")
        c = counts_of(old)
        self.assertEqual((c["pushed_late"], c["catch_ups"], c["prompts_held_most"], c["pushed"]), (9, 2, 1, 384))
        self.assertNotIn("pushed_rule_l", c)

    def test_not_counts(self):
        # an older run's coordinator endpoint's, in its node's log: not the node's
        coordinator = NET.replace("node 0", "coordinator 8")
        broken = PROTOCOL.replace("moves=0", "moves=x")     # cut or garbled: not a counts line
        self.assertEqual(counts_of("\n".join([coordinator, broken])), {})
        self.assertIsNone(counts_time(coordinator))

    def test_in_flight(self):
        budget = ("in flight: steps_in_flight 8: what fits (the settings' 16)\n"
                  "kept: retention_steps 4: what fits (the settings' 16)\n")
        line = ("   0.5 node {}: budget of stage 0 (layers 0-19): weights 1.00, KV cache 1.00, values kept 1.00, in "
                "flight 1.00, graphs 1.00, network 1.00, checkpoints 1.00, serving 1.00, scratch 1.00, fixed 1.00, "
                "page tables 0.10: running 10.10; loading 9.10 (load buffers 1.00); peak 10.10 MiB; steps_in_flight "
                "{}, retention_steps {} of 10.20")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "budget.txt").write_text(budget)
            logs = {0: line.format(0, 8, 4), 1: line.format(1, 8, 4)}
            lines, ok = in_flight(d, logs, {})
            self.assertTrue(ok)
            self.assertEqual(lines, ["  in flight by the budget: steps_in_flight 8, retention_steps 4; nodes that "
                                     "took otherwise: none"])
            logs[1] += "\n" + line.format(1, 16, 16)        # its process again, the settings' taken
            lines, ok = in_flight(d, logs, {})
            self.assertFalse(ok)
            self.assertIn("nodes that took otherwise: 1", lines[0])
        with tempfile.TemporaryDirectory() as d:     # a run before the budget said
            self.assertEqual(in_flight(d, logs, {}), ([], True))

    def test_the_last_lines(self):
        older = STEPS.replace("decode_steps=63", "decode_steps=10").replace("227.991", "100.000")
        log = "\n".join([older, "   150.000 node 0: something else", NET.replace("227.991", "160.000"), STEPS])
        self.assertEqual(counts_of(log)["decode_steps"], 63)
        self.assertEqual(counts_time(log), 227.991)
        self.assertEqual(counts_time(older), 100.0)
        self.assertIsNone(counts_time(NET))     # the steps line is the last of the three
        restarted = "\n".join([STEPS, older])    # its last process's
        self.assertEqual(counts_of(restarted)["decode_steps"], 10)

    def test_shards(self):
        log = ("   1.0 node 226: loaded shard 2 (layers 0-1, 0.11 GiB read) in 36.2 s\n"
               "   2.0 node 226: fetched shard 119 from node 115 (0.13 GiB, 3 tensors) in 11.6 s\n"
               "   3.0 node 226: could not fetch shard 7 from node 9 (2.5 s)\n")
        self.assertEqual(shard_events(log), [("loaded", 2, 36.2, -1, 0.11), ("fetched", 119, 11.6, 115, 0.13),
                                             ("fetch failed", 7, 2.5, 9, 0.0)])


class Memory(unittest.TestCase):
    TSV = ("t\tnode\tpid\thwm_mib\trss_mib\tanon_mib\tsock_mib\tkernel_mib\tfile_mib\tdirty_mib\n"
           "0.00\t0\t100\t117.00\t117.00\t110.00\t0.00\t0.50\t0.00\t0.00\n"
           "0.00\t1\t101\t118.00\t118.00\t111.00\t0.00\t0.50\t0.00\t0.00\n"
           "5.00\t0\t100\t150.00\t149.00\t140.00\t2.00\t1.00\t0.00\t0.00\n"
           "9.00\t1\t200\t130.00\t130.00\t120.00\t1.00\t1.00\t0.00\t0.00\n")

    def test_from_tsv(self):
        st = memory_from_tsv(self.TSV, cgroups=True)
        self.assertEqual(st["reset"], [100, 101])
        lines = memory_lines(st, 1, 2)
        self.assertIn("  memory, process peak: the most 150.0 MiB (node 0, stage 0), median 150.0", lines)
        self.assertIn("  memory, anonymous + socket + kernel at one look: the most 143.0 MiB (node 0, stage 0), "
                      "median 143.0", lines)
        self.assertIn("  memory once loaded (resident at the first look): 117.0-118.0 MiB", lines)
        self.assertIn("  memory of node 1 started during the run (pid 200, its shard's read included): peak "
                      "130.0 MiB, anonymous 120.0, socket 1.0", lines)

    def test_budget(self):
        b = budget_of("# stage layers  weights kv_cache kept flight graphs network checkpoints nodes scratch fixed "
                      "pages  running  loading(+buffers +fixed)  coordinator(+itself)  peak  (MiB); read a token "
                      "(MiB); tables stored (GiB)\n"
                      "stage 0 0-39  100.00 1.00 1.00 1.00 1.00 1.00 1.00 0.20 1.80 2.50 0.30  150.00  "
                      "140.00 (10.00 3.00)  145.00 (0.80)  150.00  read 50.00  tables 1.00\n"
                      "heaviest stage 0: 150.00 MiB of 200.00: fits by 50.00 MiB\n")
        self.assertEqual(b, {0: (150.0, 140.0, 150.0)})
        # an older budget's columns, by their names the same
        old = budget_of("# stage layers  weights state kept flight graphs network checkpoints fixed  running  "
                        "loading(+buffers +fixed)  peak  (MiB); read a token (MiB); tables stored (GiB)\n"
                        "stage 0 0-39  100.00 1.00 1.00 1.00 1.00 1.00 1.00 2.50  120.00  "
                        "130.00 (10.00 3.00)  130.00  read 50.00  tables 1.00\n")
        self.assertEqual(old, {0: (120.0, 130.0, 130.0)})
        lines = memory_lines(memory_from_tsv(self.TSV, cgroups=True), 1, 2, b)
        self.assertIn("  memory against the budget (budget.txt), the least margin: anonymous + socket + kernel at one "
                      "look against running, 7.0 MiB (node 0, stage 0: 143.0 of 150.0)", lines)
        st = {"most": [[0, 100, [MIB] * 8]], "first": [[0, 100, MIB]], "reset": [100],
              "cg_peak": [[0, 151 * MIB]], "cg_stall": [], "cgroups": True}
        self.assertTrue(memory_lines(st, 1, 1, b)[-1].endswith(
            "; the cgroup's peak against the peak, -1.0 MiB (node 0, stage 0: 151.0 of 150.0)"))

    def test_cgroups(self):
        st = {"most": [[0, 100, [MIB] * 8]], "first": [[0, 100, MIB]], "reset": [100],
              "cg_peak": [[0, 3 * MIB], [1, None]], "cg_stall": [[0, 2, 1500000]], "cgroups": True}
        lines = memory_lines(st, 1, 1)
        self.assertIn("  memory, the cgroup's peak since it was made (the shard's read included): the most 3.0 MiB "
                      "(node 0, stage 0)", lines)
        self.assertTrue(any("reached memory.max: 1 of 1 (the most 2 times)" in x and "1.5 s" in x for x in lines))


class Requesters(unittest.TestCase):
    def test_summary_of(self):
        """a requester's out file has its tokens and their times; what the coordinators did is in the nodes' logs. An
        old coordinator's out file has its counts too"""
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "requester0.out"
            out.write_text("tokens 5 6 7 8\nms 100.0 200.0 500.0 600.0\n")
            s = summary_of(out, [5, 6, 9, 8])
            self.assertEqual((s["same"], s["first_diff"], s["n"]), (False, 2, 4))
            self.assertEqual((s["first_ms"], s["pause_ms"], s["pause_at"]), (100.0, 300.0, 2))
            self.assertAlmostEqual(s["rate"], 3 / 0.5)
            self.assertEqual((s["recomputations"], s["assigns"]), (None, None))
            old = Path(d) / "client0.out"
            old.write_text("tokens 5 6 7 8\nms 100.0 200.0 500.0 600.0\nrecomputations 1 assigns 2\n")
            self.assertEqual((summary_of(old, [5, 6, 7, 8])["recomputations"], summary_of(old, [])["assigns"]), (1, 2))
            self.assertTrue(summary_of(Path(d) / "none.out", [])["same"])


class StepTimes(unittest.TestCase):
    def test_per_token(self):
        late = counts_of(STEPS.replace("decode_late_ns=0", "decode_late_ns=500000000"))
        lines = step_times({0: late, 1: counts_of(STEPS)}, 1, 2, slept=True)
        self.assertIn("computing 0.17 s, at all-reduces 0.05 s", lines[0])        # 10.448 / 63, 3.157 / 63
        self.assertIn("computing 0.04 s, at all-reduces 0.05 s", lines[1])        # 0.277 / 7, 0.338 / 7
        self.assertIn("0.50 s of 21.4 s computing (2.33%)", lines[2])
        self.assertEqual(len(step_times({0: late}, 1, 2, slept=False)), 2)


class Siblings(unittest.TestCase):
    """the run's record of the other thread of each node thread's core (HostNoise's): flagged above 10% busy"""

    @staticmethod
    def thread(cpu, sibling_busy, sibling_nodes=False):
        return {"cpu": cpu, "busy": 0.5, "nodes": 0.05, "burn": 0.45, "others": 0.0, "sibling": cpu + 32,
                "sibling_nodes": sibling_nodes, "sibling_busy": sibling_busy}

    def test_flagged(self):
        noise = [{"tag": "requests", "other_cpu": 0.01,
                  "threads": [self.thread(1, 0.02), self.thread(2, 0.23), self.thread(3, 0.11), self.thread(4, 0.10),
                              self.thread(5, 0.9, sibling_nodes=True)]}]
        lines = noise_lines(noise)
        flagged = [x for x in lines if "over 10% on the core's other thread" in x]
        self.assertEqual(len(flagged), 1)
        self.assertIn("of 2 of 5 node threads", flagged[0])          # 10% is not over; a node's sibling apart
        self.assertIn("CPU 2 (34 23%), CPU 3 (35 11%)", flagged[0])

    def test_idle(self):
        noise = [{"tag": "requests", "other_cpu": 0.01, "threads": [self.thread(1, 0.0), self.thread(2, 0.05)]}]
        self.assertFalse([x for x in noise_lines(noise) if "core's other thread of" in x])


if __name__ == "__main__":
    unittest.main()
