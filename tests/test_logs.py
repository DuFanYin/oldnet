"""experiments.run's readers of the nodes' and clients' files: the counts lines, the shards' lines, mem.tsv, a
client's out file, and a token's time from the counts.

  docker exec oldnet uv run python -m unittest discover -s tests -p 'test_*.py'
"""
import tempfile
import unittest
from pathlib import Path

from emulator.harness import noise_lines
from experiments.run import MIB
from experiments.run.measure import budget_of, counts_of, counts_time, memory_from_tsv, memory_lines, shard_events
from experiments.run.report import in_flight, step_times, summary_of

NET = ("   227.991 node 0: messages in: 18 tcp, 9578 udp, 3865 multicast, 46398024 bytes; out: 82 tcp, 9831 udp, "
       "256 multicast, 15074956 bytes; dropped going out 0")
PROTOCOL = ("   227.991 node 0: values pushed 384 (4588568 bytes), by rule L 0 (0 bytes) in 0 times; answered 2 (8196 "
            "bytes); checkpoints pushed 16 (9115328 bytes), answered 0 (0 bytes); pulls 1083 (at once 0 times; names: "
            "partial sums 0, inputs 0, tokens 1083); said no 681; values kept at most 1204416 bytes")
STEPS = ("   227.991 node 0: steps: decode 63 (computing 10.448 s, at all-reduces 3.157 s, for the CPU 0.000 s); "
         "prompt 1 of 7 tokens (computing 0.277 s, at all-reduces 0.338 s, for the CPU 0.000 s)")


class Counts(unittest.TestCase):
    def test_with_late(self):
        c = counts_of("\n".join([NET, PROTOCOL, STEPS + "; late 0.012 s"]))
        self.assertEqual(c["out_bytes"], 15074956)
        self.assertEqual(c["pulled_tokens"], 1083)
        self.assertEqual(c["values_kept_most"], 1204416)
        self.assertEqual((c["decode_steps"], c["decode_compute_s"], c["prompt_tokens"]), (63, 10.448, 7))
        self.assertEqual(c["late_s"], 0.012)

    def test_pieces(self):
        c = counts_of(PROTOCOL + "; messages in pieces put together 52, given up 1, pieces that did not fit 0")
        self.assertEqual((c["values_kept_most"], c["pieces_whole"], c["pieces_given_up"], c["pieces_wrong"]),
                         (1204416, 52, 1, 0))
        self.assertNotIn("pieces_whole", counts_of(PROTOCOL))

    def test_pieces_of_a_datagram(self):
        c = counts_of(PROTOCOL + "; values put together from pieces 40, pieces again 3, pieces that did not fit 1"
                      "; partial sums sent to nodes under another switch 31 (253952 bytes); names asked about 7, "
                      "pulled by piece 5; pieces given when pulled by piece 9 (10800 bytes); rule L pushes to every "
                      "taker 2")
        self.assertEqual((c["values_whole"], c["pieces_again"], c["pieces_wrong"], c["pushed_away"]), (40, 3, 1, 31))
        self.assertEqual((c["asked"], c["pulled_pieces"], c["repaired"], c["repaired_bytes"], c["pushed_rule_l_all"]),
                         (7, 5, 9, 10800, 2))
        self.assertNotIn("pieces_given_up", c)
        old = counts_of(PROTOCOL + "; messages in pieces put together 52, given up 1, pieces that did not fit 0")
        self.assertNotIn("values_whole", old)
        self.assertNotIn("asked", old)
        self.assertNotIn("asked_say", c)
        self.assertNotIn("lost_by_order", c)

    def test_asked_and_waited_for(self):
        c = counts_of(PROTOCOL + "; values put together from pieces 40, pieces again 3, pieces that did not fit 1"
                      "; partial sums sent to nodes under another switch 31 (253952 bytes); names asked about 7, "
                      "pulled by piece 5; pieces given when pulled by piece 9 (10800 bytes); rule L pushes to every "
                      "taker 2; asked only to say 4; pieces taken 70, for a value no longer taken 8; caught up 2 "
                      "times; told of a value made 3; pulled as lost by what came after them 11")
        self.assertEqual((c["asked"], c["asked_say"], c["pieces_taken"], c["pieces_not_taken"], c["caught_behind"],
                          c["promises_kept"], c["lost_by_order"]),
                         (7, 4, 70, 8, 2, 3, 11))

    def test_states_and_bulk_asks(self):
        line = PROTOCOL.replace("answered 0 (0 bytes); pulls",
                                "answered 0 (0 bytes); states given 2 (1600000 bytes); pulls")
        c = counts_of(line + "; values put together from pieces 40, pieces again 3, pieces that did not fit 1"
                      "; partial sums sent to nodes under another switch 31 (253952 bytes); names asked about 7, "
                      "pulled by piece 5; pieces given when pulled by piece or asked again of a checkpoint or state 9 "
                      "(10800 bytes); rule L pushes to every taker 2; a prompt's chunks begun ahead of the last stage "
                      "at most 3; asked only to say 4; pieces taken 70, for a value no longer taken 8; caught up 2 "
                      "times; told of a value made 3; pulled as lost by what came after them 11; a checkpoint's or "
                      "state's pieces asked 120 times")
        self.assertEqual((c["states_given"], c["states_given_bytes"], c["pulls"]), (2, 1600000, 1083))
        self.assertEqual((c["repaired"], c["repaired_bytes"], c["lost_by_order"], c["bulk_asks"]), (9, 10800, 11, 120))
        old = counts_of(PROTOCOL)
        self.assertEqual(old["pulls"], 1083)
        self.assertNotIn("states_given", old)
        self.assertNotIn("bulk_asks", old)

    def test_pushed_away(self):
        pieces = PROTOCOL + "; messages in pieces put together 52, given up 1, pieces that did not fit 0"
        c = counts_of(pieces + "; partial sums sent to nodes under another switch 31 (253952 bytes)")
        self.assertEqual((c["pieces_whole"], c["pushed_away"], c["pushed_away_bytes"]), (52, 31, 253952))
        self.assertNotIn("pushed_away", counts_of(pieces))

    def test_gave(self):
        c = counts_of(STEPS + "; late 0.012 s; graphs kept 3 (1.20 MiB, at most 2.00 MiB), built 9, run again 4, "
                      "evicted 0; the CPU let go mid-graph 17 times")
        self.assertEqual((c["late_s"], c["gave"]), (0.012, 17))
        self.assertNotIn("gave", counts_of(STEPS + "; late 0.012 s; graphs kept 3 (1.20 MiB, at most 2.00 MiB)"))

    def test_chunks_ahead(self):
        later = (PROTOCOL + "; values put together from pieces 40, pieces again 3, pieces that did not fit 1; partial "
                 "sums sent to nodes under another switch 0 (0 bytes); names asked about 7, pulled by piece 5; pieces "
                 "given when pulled by piece 9 (10800 bytes); rule L pushes to every taker 2")
        self.assertEqual(counts_of(later + "; a prompt's chunks begun ahead of the last stage at most 3")
                         ["chunks_ahead_most"], 3)
        self.assertNotIn("chunks_ahead_most", counts_of(later))

    def test_in_flight(self):
        budget = "in flight: chunks_in_flight 1, steps_in_flight 8: what fits (the settings' 14, 16)\n"
        line = ("   0.5 node {}: budget of stage 0 (layers 0-19): weights 1.00, state 1.00, values kept 1.00, in "
                "flight 1.00, graphs 1.00, network 1.00, checkpoints 1.00, scratch 1.00, fixed 1.00, page tables "
                "0.10: running 9.10; loading 9.10 (load buffers 1.00); peak 9.10 MiB; chunks_in_flight {}, "
                "steps_in_flight {} of 9.20")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "budget.txt").write_text(budget)
            logs = {0: line.format(0, 1, 8), 1: line.format(1, 1, 8)}
            lines, ok = in_flight(d, logs, {0: {"chunks_ahead_most": 1}, 1: {}})
            self.assertTrue(ok)
            self.assertEqual(lines, ["  in flight by the budget: chunks_in_flight 1, steps_in_flight 8; nodes that "
                                     "took otherwise: none; a prompt's chunks begun ahead of the last stage at most "
                                     "1 (node 0)"])
            self.assertFalse(in_flight(d, logs, {0: {"chunks_ahead_most": 2}})[1])
            logs[1] += "\n" + line.format(1, 14, 16)        # its process again, the settings' taken
            lines, ok = in_flight(d, logs, {})
            self.assertFalse(ok)
            self.assertIn("nodes that took otherwise: 1", lines[0])
        with tempfile.TemporaryDirectory() as d:     # a run before the budget said
            self.assertEqual(in_flight(d, logs, {}), ([], True))

    def test_without_late(self):
        c = counts_of(STEPS)
        self.assertEqual(c["late_s"], 0.0)
        self.assertEqual(c["prompt_allreduce_s"], 0.338)
        self.assertNotIn("out_bytes", c)

    def test_the_last_lines(self):
        older = STEPS.replace("decode 63", "decode 10").replace("227.991", "100.000")
        log = "\n".join([older, "   150.000 node 0: something else", STEPS])
        self.assertEqual(counts_of(log)["decode_steps"], 63)
        self.assertEqual(counts_time(log), 227.991)
        self.assertEqual(counts_time(older), 100.0)
        self.assertIsNone(counts_time(NET))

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
        b = budget_of("# stage layers ...\n"
                      "stage 0 0-39  100.00 1.00 1.00 1.00 1.00 1.00 1.00 2.00 2.50 0.30  150.00  "
                      "140.00 (10.00 3.00)  150.00  read 50.00  tables 1.00\n"
                      "heaviest stage 0: 150.00 MiB of 200.00: fits by 50.00 MiB\n")
        self.assertEqual(b, {0: (150.0, 140.0, 150.0)})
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


class Clients(unittest.TestCase):
    def test_summary_of(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "client0.out"
            out.write_text("tokens 5 6 7 8\nms 100.0 200.0 500.0 600.0\nrecomputations 1 assigns 2\n")
            s = summary_of(out, [5, 6, 9, 8])
            self.assertEqual((s["same"], s["first_diff"], s["n"]), (False, 2, 4))
            self.assertEqual((s["first_ms"], s["pause_ms"], s["pause_at"]), (100.0, 300.0, 2))
            self.assertAlmostEqual(s["rate"], 3 / 0.5)
            self.assertEqual((s["recomputations"], s["assigns"]), (1, 2))
            self.assertTrue(summary_of(Path(d) / "none.out", [])["same"])


class StepTimes(unittest.TestCase):
    def test_per_token(self):
        late = counts_of(STEPS + "; late 0.5 s")
        lines = step_times({0: late, 1: counts_of(STEPS)}, 1, 2, slept=True)
        self.assertIn("computing 0.17 s, at all-reduces 0.05 s", lines[0])        # 10.448 / 63, 3.157 / 63
        self.assertIn("computing 0.04 s, at all-reduces 0.05 s", lines[1])        # 0.277 / 7, 0.338 / 7
        self.assertIn("0.50 s of 21.4 s computing (2.33%)", lines[2])
        self.assertEqual(len(step_times({0: late}, 1, 2, slept=False)), 2)


class Siblings(unittest.TestCase):
    """the run's record of the other thread of each node thread's core (Noise's): flagged above 10% busy"""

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
