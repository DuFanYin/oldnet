"""A node's memory by the plan (planning/budget.h) as model-info gives it, and as experiments.run takes it: every
layout's items add up, the layers are divided as they must be, and a plan that does not fit is refused before anything
starts. Needs build/model-info and the model (skipped otherwise)."""
import functools
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments import BUILD, MODEL
from experiments.run import cli

MIB = 1 << 20
PLE_LAYER = 1                   # the model's PLE layer (its table: 10.7 GiB, in its stage's storage)
DATAGRAM = 2304                 # what the kernel charges a UDP socket for a datagram (runtime/net.h)
# a stage line's numbers after G, P, its index, first, last
BUDGET_KEYS = ("held", "experts", "kv_cache", "kept", "flight", "graphs", "network", "serving",
               "node_tables", "pulled", "scratch", "fixed", "pages", "load_buffers", "fixed_loading", "load_pages",
               "running", "loading", "peak", "read", "tables")


@functools.cache
def budgets(nodes=256, n_ctx=2048, memory_mib=0):
    """model-info --layouts: {(G, P): [a stage's {"first", "last", and BUDGET_KEYS in bytes}]}, every layout of G
    stages of P nodes, at most `nodes`; a stage's numbers are its heaviest node's; with a node's memory (MiB), of
    the division it gives."""
    out = subprocess.run([str(BUILD / "model-info"), "--layouts", str(MODEL), "--nodes", str(nodes), "--n-ctx",
                          str(n_ctx)] + (["--memory", str(memory_mib)] if memory_mib else []),
                         capture_output=True, text=True, check=True).stdout
    lay = {}
    for line in out.splitlines():
        f = line.split()
        if f[0] == "stage":
            G, P, _, first, last = map(int, f[1:6])
            lay.setdefault((G, P), []).append(dict(first=first, last=last,
                                                   **dict(zip(BUDGET_KEYS, map(int, f[6:]), strict=True))))
    return lay


def ready(test):
    if not (BUILD / "model-info").exists() or not Path(MODEL).exists():
        test.skipTest("no build/model-info or no model")


class Layouts(unittest.TestCase):
    def setUp(self):
        ready(self)
        self.layout = budgets()

    def test_items_add_up(self):
        """every layout of 1 to 256 nodes: its stages divide the 40 layers, each at least one; running, loading and
        the peak are the sums of their items. What a node makes for others and its tables follow from the layout, not
        the stage: the same on each; its tables, 2000 bytes a node (what it heard of each, the coordinator's maps of
        them, the names each may wait for: protocol/memory.cpp) and the pieces its link up gives in a timeout, 20
        952 bytes a node (its entry among those heard, with its record, 272, and among the coordinators heard, 48; when
        it was last known alive, 8; the graph's, 272: its places on the graph's lists and their heads, its entry among a
        1053 bytes a node (its entry among those heard, with its record and its places among those looked at again by
        their times, 320; when it was last known alive, whether it was taken as gone at the last look and its place among those that
        were or were not, 57; its stage and how far its log of the request is, and its place among its stage's by that,
        56; the graph's, 268: its places on the graph's lists and their heads, its entry among a
        shard's guests, the shards it left and those it stores besides; its roster's entry, 264, the twelve shards it
        left last among it, and what was told to it, 88);
        twice a bit a shard of what each node's storage holds besides the layout's, in bytes (what is heard of it, and
        its roster's entry); 16 requesters heard, an entry each, 272 bytes, what the roster told each,
        136, and the place of its request among the headers, 328; of the request it computes, its header: 8 bytes a
        its roster's entry); 16 requesters heard, an entry each, 320 bytes, and the place of its request among
        the headers, 352; of the request it computes, its header: 8 bytes a
        position, as it came and as it is read, and a token a position, 48 each; the pieces its link up gives in a timeout, 20 Mbit/s for 4 s in pieces of 896 bytes, 11160, 64 bytes
        each; the places on it of the values given last, each a piece's at least, which stay for four times the 73 ms
        until an ask is said again: 814, 192 bytes each; and the asks it keeps (Give::Most), 160 bytes each: for what
        is in its storage, of its shard's weights, of its logs and of its lane, as many each as its link up gives pieces
        in the 73 ms until an ask is said again, 203; for what it is to make, what those who take it ask for
        were it the one node of its shard left, as many of each other shard as a shard has nodes (two at the least):
        P - 1 others its part and its slice of the sum of each all-reduce (two a layer, a third in the PLE layer) and of
        the handoff's, of the step they compute and of the next; P the handoff's two values of the step they compute and
        of the two they ask ahead"""
        self.assertEqual(len(self.layout), sum(min(40, 256 // P) for P in (1, 2, 4, 8, 16)))
        for (G, P), st in self.layout.items():
            self.assertEqual(len(st), G)
            self.assertEqual([s["first"] for s in st], [0] + [s["last"] + 1 for s in st[:-1]])
            self.assertEqual(st[-1]["last"], 39)
            self.assertEqual({(s["serving"], s["node_tables"]) for s in st}, {(st[0]["serving"], st[0]["node_tables"])})
            self.assertEqual(st[0]["node_tables"], 2000 * G * P + 11160 * 64)
            # (the PLE layer's products an all-reduce more, where they are split)
            rounds = [1 + (P > 1 and max(2 * (s["last"] - s["first"] + 1) + (ple and s["first"] <= PLE_LAYER <= s["last"])
                                         for s in st)) for ple in (0, 1)]
            self.assertIn(st[0]["node_tables"] - 952 * N - 2 * N * ((S + 7) // 8) - 16 * (272 + 136 + 328) - 11160 * 64 -
            self.assertIn(st[0]["node_tables"] - 1053 * N - 2 * N * ((S + 7) // 8) - 16 * (320 + 352) - 11160 * 64 -
                          814 * 192 - 2048 * (8 + 48),
                          [(3 * 203 + 2 * ((P - 1) * 2 * r * 2 + P * 2 * 3)) * 160 for r in rounds])
            for s in st:
                self.assertLessEqual(s["first"], s["last"])
                self.assertEqual(s["running"], sum(s[k] for k in ("held", "kv_cache", "kept", "flight", "graphs",
                                                                  "network", "serving", "node_tables",
                                                                  "pulled", "scratch", "fixed", "pages")))
                self.assertEqual(s["loading"], s["held"] + s["load_buffers"] + s["network"] + s["node_tables"] +
                                 s["pulled"] + s["fixed_loading"] + s["load_pages"])
                # the page tables: a 512th of what the rest maps, and 72 KiB
                self.assertEqual(s["pages"], (s["running"] - s["pages"]) // 512 + (72 << 10))
                self.assertEqual(s["load_pages"], (s["loading"] - s["load_pages"]) // 512 + (72 << 10))
                self.assertEqual(s["peak"], max(s["running"], s["loading"]))
                self.assertLess(s["experts"], s["held"])
                # layer 0's stage stores the token embeddings, the PLE layer's the PLE table
                self.assertEqual(s["tables"] > 0, s["first"] <= PLE_LAYER)

    def test_known(self):
        """every node holds each layer's hyper-connection mixes and router whole (the network's spec splits only the
        (16 steps in flight, 16 kept): 14 x 16 needs 228.07 MiB, 24 x 8 232.47 and 13 x 16 276.76 (its stage of four
        layers); with what fits, 14 x 16 does with 3 steps in flight and one kept, and 24 x 8 and 13 x 16 not even
        with one of each.
        division that fits. The network item holds the UDP sockets' buffers (planning/sockets.h, udp_room): in datagrams,
        what the link carries each way in two ticks of 25 ms (488 at 100 Mbit/s down, 97 at 20 up) and one from each
        of the 224 nodes and one more, the datagrams going out twice (held until the core has sent them); and a shard's
        ranges, two coming and two waiting to be written, 1 MiB each (planning/sockets.h, network_bound)"""
        PLE layer's products: model/costs/splits.h), so a stage of three layers takes all of 200 MiB: 14 x 16 needs
        199.62 MiB, 24 x 8 205.82 and 13 x 16 244.93 (its stage of four layers), a memory given or none. The network
        199.70 MiB, 24 x 8 205.86 and 13 x 16 245.03 (its stage of four layers), a memory given or none. The network
        item holds the UDP sockets' buffers (planning/sockets.h, udp_room): in
        from each of the 224 nodes and one more, the datagrams going out twice (held until the core has sent them). What
        a node pulls into its storage (Residence::held_most): two ranges on their way of each of as many nodes as its
        link down takes links up at once (100 / 20: 5), and one more come and waiting to be written while one is
        written, 512 KiB each and what a value held costs, 192 bytes; and a bit a range of the largest whole it may
        pull, stage 0's tables of 12.06 GB, 23004 ranges, 2876 bytes"""
        most = {k: max(s["peak"] for s in self.layout[k]) / MIB for k in ((14, 16), (24, 8), (13, 16))}
        self.assertAlmostEqual(most[14, 16], 228.07, places=2)
        self.assertAlmostEqual(most[24, 8], 232.47, places=2)
        self.assertAlmostEqual(most[13, 16], 276.76, places=2)
        self.assertEqual({(st[0]["steps"], st[0]["retention_steps"]) for st in self.layout.values()}, {(16, 16)})
        self.assertEqual(self.layout[14, 16][0]["network"], ((488 + 1 + 224) + 2 * (97 + 1 + 224)) * DATAGRAM + 4 * MIB)
        self.assertAlmostEqual(most[14, 16], 199.62, places=2)
        self.assertAlmostEqual(most[24, 8], 205.82, places=2)
        self.assertAlmostEqual(most[13, 16], 244.93, places=2)
        self.assertAlmostEqual(most[14, 16], 199.70, places=2)
        self.assertAlmostEqual(most[24, 8], 205.86, places=2)
        self.assertAlmostEqual(most[13, 16], 245.03, places=2)
        self.assertEqual(self.layout[14, 16][0]["network"], ((488 + 1 + 224) + 2 * (97 + 1 + 224)) * DATAGRAM)
        a_range = 512 << 10
        ranges_most = max(-(-s[k] // a_range) for s in self.layout[14, 16] for k in ("held", "tables"))  # 23004
        self.assertEqual(self.layout[14, 16][0]["pulled"], (2 * 5 + 2 - 1) * (a_range + 192) + (ranges_most + 7) // 8)
        fit = budgets(memory_mib=200)
        self.assertEqual([fit[k][0]["steps"] for k in ((14, 16), (24, 8), (13, 16))], [3, 1, 1])
        self.assertAlmostEqual(max(s["peak"] for s in fit[14, 16]) / MIB, 199.23, places=2)
        self.assertAlmostEqual(max(s["peak"] for s in fit[24, 8]) / MIB, 204.57, places=2)
        self.assertAlmostEqual(max(s["peak"] for s in fit[13, 16]) / MIB, 242.09, places=2)
        for k in ((14, 16), (24, 8), (13, 16)):
            self.assertEqual(max(s["peak"] for s in fit[k]), max(s["peak"] for s in self.layout[k]))

        one in flight and one kept (and is refused), never more in flight or kept than the settings' 16; the fewest
        nodes that fit 200 MiB: 160, 40 x 4 (a layer a stage) with its 16 in flight and two kept; then 224, 14 x 16 at
        3 in flight, and 240, 15 x 16"""
                self.assertTrue(1 <= st[0]["steps"] <= 16 and 1 <= st[0]["retention_steps"] <= 16, (mem, G, P))
        self.assertEqual(fitting[:3], [(160, 40), (224, 14), (240, 15)])
                         [(16, 2), (3, 1)])
    def test_fits_200(self):
        """of at most 256 nodes four layouts fit 200 MiB: 40 x 4 (a layer a stage), 12.76 MiB to spare, and those of 16
        nodes a stage whose stages are of three layers at most, 16, 15 and 14 of them, by 0.43 MiB or less; the next
        takes 0.84 MiB more than there is, 32 x 8's"""
        """of at most 256 nodes four layouts fit 200 MiB: 40 x 4 (a layer a stage), 12.74 MiB to spare, and those of 16
        nodes a stage whose stages are of three layers at most, 16, 15 and 14 of them, by 0.34 MiB or less; the next
        takes 0.89 MiB more than there is, 32 x 8's"""
        most = {k: max(s["peak"] for s in st) / MIB for k, st in budgets(memory_mib=200).items()}
        self.assertEqual(sorted(most, key=most.get)[:5], [(40, 4), (16, 16), (15, 16), (14, 16), (32, 8)])
        self.assertAlmostEqual(most[40, 4], 187.24, delta=0.006)
        self.assertAlmostEqual(most[16, 16], 199.57, delta=0.006)
        self.assertAlmostEqual(most[40, 4], 187.26, delta=0.006)
        self.assertAlmostEqual(most[16, 16], 199.66, delta=0.006)
        self.assertLess(most[14, 16], 200)
        self.assertAlmostEqual(most[32, 8], 200.84, delta=0.006)
        self.assertAlmostEqual(most[32, 8], 200.89, delta=0.006)

    def test_division(self):
        """14 x 16 with 200 MiB: the fastest at a prompt that fits, 2, 3 x 12, 2 (stage 0's PLE layer waits at an
        all-reduce more than a layer's two, so a stage of three would pace the prompt; the last stage the lighter with
        the head's mix); with no memory given, the lightest, the same (every stage holds its rows of the head); 24 x
        8's PLE layer in a stage of its own, which reads its table"""
        fit = budgets(memory_mib=200)
        self.assertEqual([s["last"] - s["first"] + 1 for s in fit[14, 16]], [2] + [3] * 12 + [2])
        self.assertEqual([s["last"] - s["first"] + 1 for s in self.layout[14, 16]], [2] + [3] * 12 + [2])
        ple = [s for s in self.layout[24, 8] if s["first"] <= PLE_LAYER <= s["last"]]
        self.assertEqual((ple[0]["first"], ple[0]["last"]), (PLE_LAYER, PLE_LAYER))
        # its stage reads its table (Layout::table_stages): its nodes keep a step's rows of it with the step's values,
        # as stage 0's do the embeddings', for the 32 steps kept and in flight, 8 tokens each, 2176 bytes a token (a row
        # of the embeddings) and 1152 (16 rows of the PLE table); and the PLE layer's own all-reduce, kept as in flight.
        # Stages 0 - 2 are of a layer each
        # as stage 0's do the embeddings', for the 9 steps whose values are held whole (steps_held_most: the one
        # computed and the next, two the storage has not written, five the log is filled with), 8 tokens each, 2176
        # bytes a token (a row of the embeddings) and 1152 (16 rows of the PLE table); and the PLE layer's own
        # all-reduce, kept as in flight. Stages 0 - 2 are of a layer each
        st = self.layout[24, 8]
        self.assertEqual([s["last"] - s["first"] for s in st[:3]], [0, 0, 0])
        self.assertEqual(st[0]["kept"] - st[2]["kept"], 32 * 8 * 2176)
        self.assertEqual(st[1]["kept"] - st[2]["kept"], 32 * (st[1]["flight"] - st[2]["flight"]) + 32 * 8 * 1152)
        self.assertEqual(st[0]["kept"] - st[2]["kept"], 9 * 8 * 2176)
        self.assertEqual(st[1]["kept"] - st[2]["kept"], 9 * (st[1]["flight"] - st[2]["flight"]) + 9 * 8 * 1152)


class Refused(unittest.TestCase):
    """experiments.run asks the budget before anything starts (cli.check_budget)"""

    def check(self, G, P, *more, device=("--emulate", "duo256m")):
        ready(self)
        a = cli.options([*device, "--stages", str(G), "--P", str(P), *more], checking=False)
        with tempfile.TemporaryDirectory() as tmp:
            try:
                cli.check_budget(a, Path(tmp))
                refused = None
            except SystemExit as e:
                refused = str(e)
            budget = (Path(tmp) / "budget.txt").read_text()
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["budget.txt"])
        return refused, budget

    def test_fits(self):
        """20 x 16 on its 321 nodes (one more, to be spared for the coordinator's role): the PLE layer's products
        split, the mixes whole"""
        refused, budget = self.check(20, 16)
        self.assertIsNone(refused)
        self.assertIn("splits: ple", budget)
        self.assertIn("in flight: steps_in_flight 16 (the settings')", budget)
        self.assertIn("kept: retention_steps 16 (the settings')", budget)
        self.assertIn("graphs: what they need, at most the cap (16.00 MiB): the heaviest stage's 14.57 MiB", budget)
        self.assertIn("heaviest stage 19: 186.17 MiB of 200.00: fits by 13.83 MiB", budget)
        self.assertIn("heaviest stage 19: 161.04 MiB of 200.00: fits by 38.96 MiB", budget)
        self.assertIn("heaviest stage 19: 161.11 MiB of 200.00: fits by 38.89 MiB", budget)

        many as the storage takes) keeps 7 of the settings' 16 in 190 MiB, its 16 in flight; in 180 only 11 fit in
        flight with one kept, and only that one is; the division the same (two layers a stage); the settings' fewer are
        taken as they are"""
        for mem, flight, kept, peak in (
                (190, "steps_in_flight 16 (the settings')", "retention_steps 7: what fits (the settings' 16)",
                 "189.11 MiB of 190.00: fits by 0.89"),
                (180, "steps_in_flight 11: what fits (the settings' 16)",
                 "retention_steps 1: what fits (the settings' 16)", "179.16 MiB of 180.00: fits by 0.84")):
    def test_same_with_less(self):
        """20 x 16 storing five shards: what a node takes is the same whatever its memory, down to the least it fits;
        with less it is refused"""
        for mem, says in ((203, "161.04 MiB of 203.00: fits by 41.96"), (162, "161.04 MiB of 162.00: fits by 0.96")):
        for mem, says in ((203, "161.11 MiB of 203.00: fits by 41.89"), (162, "161.11 MiB of 162.00: fits by 0.89")):
            refused, budget = self.check(20, 16, "--store", "5", "--node-mem", str(mem))
            self.assertIsNone(refused)
            self.assertIn("in flight: " + flight, budget)
            self.assertIn("kept: " + kept, budget)
            self.assertIn(says, budget)
            self.assertEqual([ln.split()[2] for ln in budget.splitlines() if ln.startswith("stage ")],
                             [f"{2 * g}-{2 * g + 1}" for g in range(20)], mem)
        refused, budget = self.check(20, 16, "--store", "5", "--set", "retention_steps=1")
        self.assertIn("kept: retention_steps 1 (the settings')", budget)
        self.assertIn("heaviest stage 19: 183.68 MiB of 200.00: fits by 16.32 MiB", budget)
        refused, budget = self.check(20, 16, "--store", "5", "--node-mem", "159")
        self.assertIn("refused before anything started", refused or "")

    def test_refused(self):
        """9 x 16, a stage of five layers, does not fit, by 96.32 MiB"""
        """9 x 16, a stage of five layers, does not fit, by 96.43 MiB"""
        refused, budget = self.check(9, 16)
        self.assertIn("refused before anything started", refused or "")
        self.assertIn("in flight: steps_in_flight 1: what fits (the settings' 16)", budget)
        self.assertIn("kept: retention_steps 1: what fits (the settings' 16)", budget)
        self.assertIn("DOES NOT FIT by 103.05 MiB", budget)
        self.assertIn("DOES NOT FIT by 96.32 MiB", budget)
        self.assertIn("DOES NOT FIT by 96.43 MiB", budget)

    def test_sockets(self):
        """a plan whose sockets ask more than the device's limits (net.core.rmem_max and wmem_max, 4 MiB each on the
        duo256m) is refused, whatever the memory. A socket holds what its link carries in two ticks of 25 ms, in
        datagrams of the least MTU, and one from each of the nodes and one more, the kernel charging 2304 bytes each
        and a socket asking half what it counts: at 1000 Mbit/s down, 4882 datagrams, with the 12 nodes' and one 4895,
        5639040 bytes to receive, over; at 20 up 97 and 13, 126720 to send; at the network's 100 down, 488 and 13,
        577152"""
        refused, budget = self.check(2, 4, "--nodes", "12", "--node-mem", "100000", "--down-mbit", "1000")
        why = "a UDP socket's receive buffer asks 5639040 bytes, more than the device's net.core.rmem_max, 4194304"
        self.assertIn(why, refused or "")
        self.assertIn("in flight: steps_in_flight 16 (the settings')", budget)
        self.assertIn("sockets: a UDP socket asks at most 5639040 bytes to receive, 126720 to send; DOES NOT FIT: "
                      + why, budget)
        refused, budget = self.check(2, 4, "--nodes", "12", "--node-mem", "100000")
        self.assertIsNone(refused)
        self.assertIn("sockets: a UDP socket asks at most 577152 bytes to receive, 126720 to send; the device's "
                      "net.core.rmem_max 4194304, wmem_max 4194304: fit", budget)

        settings' 16 too; on the host too"""
        for G, P, K, device in ((14, 16, 3, ("--emulate", "duo256m")), (14, 16, 16, ("--emulate", "duo256m")),
    def test_node_mem_fits(self):
        """--node-mem fits: the least memory the plan's heaviest node fits; on the host too"""
        for G, P, device in ((14, 16, ("--emulate", "duo256m")), (2, 2, ())):
            refused, budget = self.check(G, P, "--node-mem", "fits", device=device)
            self.assertIsNone(refused)
            self.assertIn(f"in flight: steps_in_flight {K}" + (" (the settings')" if K == 16 else
                                                                 ": what fits (the settings' 16)"), budget)
            self.assertIn("kept: retention_steps 1: what fits (the settings' 16)", budget)
            self.assertRegex(budget, r"fits by 0\.0[0-2] MiB")


if __name__ == "__main__":
    unittest.main()
