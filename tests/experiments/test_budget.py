"""A node's memory by the plan (planning/budget.h) as model-info gives it, and as experiments.run takes it: every
layout's items add up, the layers are divided as they must be, and a plan that does not fit is refused before anything
starts. Needs build/model-info and the model (skipped otherwise)."""
import functools
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from common.budget import figures_of, numbers_in, said_of, stage_bytes_of
from experiments import BUILD, MODEL
from experiments.run import options
from experiments.run.budget import check_budget, logged_of, storage_each

MIB = 1 << 20
PLE_LAYER = 1                   # the model's PLE layer (its table: 10.7 GiB, in its stage's storage)
DATAGRAM = 2304                 # what the kernel charges a UDP socket for a datagram (runtime/udp_socket.h)


@functools.cache
def budgets(nodes=256, n_ctx=2048, memory_mib=0):
    """model-info --layouts: {(G, P): [a stage's items in bytes, its first and last layer]}, every layout of G stages of
    P nodes, at most `nodes`; a stage's numbers are its heaviest node's; with a node's memory (MiB), of the division it
    gives."""
    out = subprocess.run([str(BUILD / "model-info"), "--layouts", str(MODEL), "--nodes", str(nodes), "--n-ctx",
                          str(n_ctx)] + (["--memory", str(memory_mib)] if memory_mib else []),
                         capture_output=True, text=True, check=True).stdout
    lay = {}
    for text in out.split("layout: ")[1:]:      # (a layout's line, then its stages')
        said = numbers_in(text.splitlines()[0])
        lay[said["G"], said["P"]] = stage_bytes_of(text)
    return lay


def ready(test):
    if not (BUILD / "model-info").exists() or not Path(MODEL).exists():
        test.skipTest("no build/model-info or no model")


def names_asked(G, P, table_stages, own):
    """how many names a node of G x P shards asks for itself at once, at the most (the docstring of Layouts' budget says
    of what); table_stages: how many stages read tables; own: the all-reduces of a stage but the handoff's"""
    gathered = P * len(range(0, G - 1, P)) if G * P > 1 else 0
    step = 2 * P + gathered + 2 * P + own * 2 * P
    ahead = 2 * (2 * P + 2)
    on_demand = min(2048, 2 * P) + min(2048, table_stages * 2 * P * 8)
    return 5 * 2 + 32 + 16 + step + ahead + on_demand + 1 + 5 * (own + 3)


class Layouts(unittest.TestCase):
    def setUp(self):
        ready(self)
        self.layout = budgets()

    def test_items_add_up(self):
        """every layout of 1 to 256 nodes: its stages divide the 40 layers, each at least one; running, loading and
        the peak are the sums of their items. What a node makes for others and its tables follow from the layout, not
        the stage: the same on each. Its tables (max_memory_bytes), of N nodes, each its own shard here (S = N):
        1053 bytes a node (its entry among those heard, with its record and its places among those looked at again by
        their times, 320; when it was last known alive, whether it was taken as failed at the last look and its place
        among those that were or were not, 57; its stage and how far its log of the request is, and its place among its
        stage's by that, 56; the graph's, 268: its places on the graph's lists and their heads, its entry among a
        shard's guests, the shards it left and those it stores besides; its roster's entry, 264, the twelve shards it
        left last among it, and what was told to it, 88);
        twice a bit a shard of what each node's storage holds besides the layout's, in bytes (what is heard of it, and
        its roster's entry); 16 requesters heard, an entry each, 320 bytes, and the place of its request among
        the headers, 352; of the request it computes, its header: 8 bytes a
        position, as it came and as it is read, and a token a position, 48 each; of each of the 16 requesters, a
        request on its way in pieces: 4 bytes a position and 20 before them, and a parity, 896; the pieces its
        uplink gives in a timeout, 20 Mbit/s for 4 s in pieces of 896 bytes, 11160, 48 bytes each; the places on it of
        the values given last, each a piece's at least, which stay for four times the 73 ms until an ask is said again:
        814, 208 bytes each; the five slots of its downlink, 16 bytes each; and the asks it keeps
        (KeptAskTable::max_count), 160 bytes each: for what is in its storage, of its shard's weights, of its logs and
        of its lane, as many each as its uplink gives pieces in the 73 ms until an ask is said again, 203; for what it
        is to make, what those who take it ask for were it the one node of its shard left, as many of each other shard
        as a shard has nodes (two at the least): P - 1 others its part and its slice of the sum of each all-reduce (two
        a layer, a third in the PLE layer) and of the handoff's, of the step they compute and of the next; P the
        handoff's two values of the step they compute and of the two they ask ahead; and each of those once more by its
        asker, 64 bytes; and the names it asks for itself at once, 1096 bytes each, 176 more of what is known of an ask
        kept, with a step a stage, and 48 more of the node it is asked from, whose values are counted: two ranges of
        each of the five nodes it pulls weights of; 32 names of what its headers lack and the request of each of 16
        requesters; of its run, the step it computes (2 P names an all-reduce: the handoff before and the head's, with
        the parts its shard gathers), its stage's own of one step, of each of the two steps ahead the handoff, the
        input and the rows, what its jobs are made of (the last stage's output for each of 2 P askers, a step's 8
        tokens for each of them a stage that reads tables, no more of either than 2048), the request, and what its log
        is filled with, of five steps the input and the sums of its all-reduces"""
        self.assertEqual(len(self.layout), sum(min(40, 256 // P) for P in (1, 2, 4, 8, 16)))
        for (G, P), st in self.layout.items():
            self.assertEqual(len(st), G)
            self.assertEqual([s["first"] for s in st], [0] + [s["last"] + 1 for s in st[:-1]])
            self.assertEqual(st[-1]["last"], 39)
            self.assertEqual({(s["serving"], s["nodes"]) for s in st}, {(st[0]["serving"], st[0]["nodes"])})
            N = S = G * P
            table_stages = sum(s["tables"] > 0 for s in st)
            # (the PLE layer's products an all-reduce more, where they are split)
            rounds = [1 + (P > 1 and max(2 * (s["last"] - s["first"] + 1) +
                                         (ple and s["first"] <= PLE_LAYER <= s["last"])
                                         for s in st)) for ple in (0, 1)]
            self.assertIn(st[0]["nodes"] - 1053 * N - 2 * N * ((S + 7) // 8) - 16 * (320 + 352) - 11160 * 48 -
                          814 * 208 - 5 * 16 - 2048 * (8 + 48) - 16 * (2048 * 4 + 20 + 896),
                          [(3 * 203 + m) * 160 + m * 64 + 4 * G +
                           names_asked(G, P, table_stages, r - 1) * (1096 + 176 + 48)
                           for r in rounds for m in (2 * ((P - 1) * 2 * r * 2 + P * 2 * 3),)])
            for s in st:
                self.assertLessEqual(s["first"], s["last"])
                self.assertEqual(s["running"], sum(s[k] for k in ("weights", "kv_cache", "kept", "flight", "graphs",
                                                                  "network", "serving", "nodes",
                                                                  "pulled", "scratch", "fixed", "pages")))
                self.assertEqual(s["loading"], s["weights"] + s["load_buffers"] + s["network"] + s["nodes"] +
                                 s["pulled"] + s["fixed_loading"] + s["load_pages"])
                # the page tables: a 512th of what the rest maps, and 72 KiB
                self.assertEqual(s["pages"], (s["running"] - s["pages"]) // 512 + (72 << 10))
                self.assertEqual(s["load_pages"], (s["loading"] - s["load_pages"]) // 512 + (72 << 10))
                self.assertEqual(s["peak"], max(s["running"], s["loading"]))
                self.assertLess(s["experts"], s["weights"])
                # layer 0's stage stores the token embeddings, the PLE layer's the PLE table
                self.assertEqual(s["tables"] > 0, s["first"] <= PLE_LAYER)

    def test_known(self):
        """every node holds each layer's hyper-connection mixes and router whole (the network's spec splits only the
        PLE layer's products: planning/step_time.h), so a stage of three layers takes about 200 MiB: 14 x 16 needs
        199.97 MiB, 24 x 8 205.75 and 13 x 16 245.50 (its stage of four layers), a memory given or none. The network
        item holds the UDP sockets' buffers (planning/sockets.h, udp_room): in datagrams, what the link carries each way
        in two ticks of 25 ms (488 at 100 Mbit/s down, 97 at 20 up), one more, and the messages of that time
        (max_messages_at_once: 241 on 14 x 16 of a node a shard, whatever the nodes), the datagrams going out twice
        (that wait until the core has sent them). What a node pulls into its storage (HostedShard::max_memory_bytes):
        two ranges on their way of each of as many nodes as its downlink takes uplinks at once (100 / 20: 5), and one
        more come and waiting to be written while one is written, 512 KiB each and what a value held costs, 192 bytes;
        and a bit a range of the largest whole it may pull, stage 0's tables of 12.06 GB, 23004 ranges, 2876 bytes"""
        max_peak_mib = {k: max(s["peak"] for s in self.layout[k]) / MIB for k in ((14, 16), (24, 8), (13, 16))}
        self.assertAlmostEqual(max_peak_mib[14, 16], 199.97, places=2)
        self.assertAlmostEqual(max_peak_mib[24, 8], 205.75, places=2)
        self.assertAlmostEqual(max_peak_mib[13, 16], 245.50, places=2)
        self.assertEqual(self.layout[14, 16][0]["network"], ((488 + 1 + 241) + 2 * (97 + 1 + 241)) * DATAGRAM)
        a_range = 512 << 10
        max_ranges = max(-(-s[k] // a_range) for s in self.layout[14, 16] for k in ("weights", "tables"))  # 23004
        self.assertEqual(self.layout[14, 16][0]["pulled"], (2 * 5 + 2 - 1) * (a_range + 192) + (max_ranges + 7) // 8)
        fit = budgets(memory_mib=200)
        for k in ((14, 16), (24, 8), (13, 16)):
            self.assertEqual(max(s["peak"] for s in fit[k]), max(s["peak"] for s in self.layout[k]))

    def test_fits_200(self):
        """of at most 256 nodes four layouts fit 200 MiB: 40 x 4 (a layer a stage), 12.50 MiB to spare, and those of
        16 nodes a stage whose stages are of three layers at most, 16, 15 and 14 of them, 0.25, 0.15 and 0.03 MiB to
        spare. 32 x 8 takes 0.47 MiB more than there is"""
        max_peak_mib = {k: max(s["peak"] for s in st) / MIB for k, st in budgets(memory_mib=200).items()}
        self.assertEqual(sorted(max_peak_mib, key=max_peak_mib.get)[:5],
                         [(40, 4), (16, 16), (15, 16), (14, 16), (32, 8)])
        self.assertAlmostEqual(max_peak_mib[40, 4], 187.50, delta=0.006)
        self.assertAlmostEqual(max_peak_mib[16, 16], 199.75, delta=0.006)
        self.assertEqual({k for k in max_peak_mib if max_peak_mib[k] < 200}, {(40, 4), (16, 16), (15, 16), (14, 16)})
        self.assertAlmostEqual(max_peak_mib[14, 16], 199.97, delta=0.006)
        self.assertAlmostEqual(max_peak_mib[32, 8], 200.47, delta=0.006)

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
        # as stage 0's do the embeddings', for the 9 steps whose values are held whole (max_steps_in_memory: the
        # one computed and the next, two the storage has not written, five the log is filled with), 8 tokens each, 2176
        # bytes a token (a row of the embeddings) and 1152 (16 rows of the PLE table); and the PLE layer's own
        # all-reduce, kept as in flight. Stages 0 - 2 are of a layer each
        st = self.layout[24, 8]
        self.assertEqual([s["last"] - s["first"] for s in st[:3]], [0, 0, 0])
        self.assertEqual(st[0]["kept"] - st[2]["kept"], 9 * 8 * 2176)
        self.assertEqual(st[1]["kept"] - st[2]["kept"], 9 * (st[1]["flight"] - st[2]["flight"]) + 9 * 8 * 1152)


class Refused(unittest.TestCase):
    """experiments.run asks the budget before anything starts (budget.check_budget)"""

    def check(self, G, P, *more, device=("--emulate", "duo256m")):
        ready(self)
        o = options.parse([*device, "--stages", str(G), "--shards-per-stage", str(P), *more])
        with tempfile.TemporaryDirectory() as tmp:
            try:
                check_budget(o, Path(tmp))
                refused = None
            except SystemExit as e:
                refused = str(e)
            budget = (Path(tmp) / "budget.txt").read_text()
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["budget.txt"])
        return refused, budget

    def test_fits(self):
        """20 x 16 on its 320 nodes: the PLE layer's products split, the mixes whole"""
        refused, budget = self.check(20, 16)
        self.assertIsNone(refused)
        self.assertIn("splits: ple", budget)
        self.assertIn("graphs: what they need, at most the cap (16.00 MiB): the heaviest stage's 14.57 MiB", budget)
        self.assertIn("heaviest stage 19: 160.80 MiB of 200.00: fits by 39.20 MiB", budget)

    def test_storage(self):
        """an emulated node's storage holds twice what its logs come to, by the budget: on 2 x 2, whose stages are of
        20 layers, 0.41 MiB a token at most; on 20 x 16 less than the least it is given does for a short request"""
        _, budget = self.check(2, 2, "--node-mem", "6144")
        self.assertAlmostEqual(logged_of(budget), 0.4, delta=0.01)
        self.assertEqual(storage_each(31, budget), 25)
        _, budget = self.check(20, 16)
        self.assertEqual([storage_each(n, budget) for n in (23, 182)], [8, 45])

    def test_same_with_less(self):
        """20 x 16 storing five shards: what a node takes is the same whatever its memory, down to the least it fits;
        with less it is refused"""
        for mem, says in ((203, "160.80 MiB of 203.00: fits by 42.20"), (161, "160.80 MiB of 161.00: fits by 0.20")):
            refused, budget = self.check(20, 16, "--shards-per-node", "5", "--node-mem", str(mem))
            self.assertIsNone(refused)
            self.assertIn(says, budget)
            self.assertEqual([ln.split()[2] for ln in budget.splitlines() if ln.startswith("stage ")],
                             [f"{2 * g}-{2 * g + 1}" for g in range(20)], mem)
        refused, budget = self.check(20, 16, "--shards-per-node", "5", "--node-mem", "159")
        self.why(refused, budget, "the plan's heaviest node takes 160.80 MiB, more than its memory, 159.00 MiB")

    def test_refused(self):
        """9 x 16, a stage of five layers, does not fit, by 97.38 MiB"""
        refused, budget = self.check(9, 16)
        self.why(refused, budget, "the plan's heaviest node takes 297.38 MiB, more than its memory, 200.00 MiB")
        self.assertIn("DOES NOT FIT by 97.38 MiB", budget)

    def test_refused_for(self):
        """a reason of each sort, as the budget says it: a number chosen out of its range, a storage too small, on one
        kind of the nodes' devices alone, a model on one shard; and of two at once the first"""
        for G, P, said, why in (
                (2, 2, ["--set", "failure_timeout_ms=1000"],
                 r"failure_timeout_ms: a timeout of 1000 ms is less than the \d+ ms that leave .*"),
                (2, 2, ["--set", "refresh_interval_ms=10"],
                 r"refresh_interval_ms: a refresh interval of 10 ms is less than the 73 ms an answer takes"),
                (2, 2, ["--set", "refresh_interval_ms=3900", "--set", "failure_timeout_ms=4000"],
                 r"failure_timeout_ms: a timeout of 4000 ms is less than the \d+ ms that leave .*"),
                (2, 2, ["--kind", "old:3:storage-gb=1"],
                 r"device old \(nodes 3\): node 3's storage holds [\d.]+ GB .* than the device's storage, 1.00 GB"),
                (1, 1, [], "a layout of 1 shard: .*")):
            self.why(*self.check(G, P, *said, "--node-mem", "20000"), why, exact=False)
        self.why(*self.check(2, 2, "--node-mem", "100", "--set", "refresh_interval_ms=10"),
                 r"the plan's heaviest node takes .* MiB, more than its memory, 100.00 MiB", exact=False)

    def test_failure_timeout(self):
        """where nodes gossip seldom, a live node's news gets older than the default failure timeout allows: the run's
        plan says a longer one. One that --set gives is kept, and refused"""
        seldom = ("--node-mem", "20000", "--set", "gossip_interval_ms=2000")
        refused, budget = self.check(2, 2, *seldom)
        self.assertIsNone(refused)
        f = figures_of(budget)
        self.assertGreater(f["F_ms"], 4000)
        self.assertAlmostEqual(f["F_ms"], f["F_least_ms"], delta=1)     # (the least, in whole ms)
        self.assertIn(f"plan: set failure_timeout_ms {f['F_ms']:.0f}\n", budget)
        self.why(*self.check(2, 2, *seldom, "--set", "failure_timeout_ms=4000"),
                 r"failure_timeout_ms: a timeout of 4000 ms is less than the \d+ ms that leave .*", exact=False)

    def why(self, refused, budget, why, exact=True):
        """the reason said, all of it, before the budget's text, which has the same"""
        said = re.search(r"by its budget \((.*)\) before anything started", (refused or "").splitlines()[0])
        self.assertIsNotNone(said, refused)
        self.assertRegex(said[1], f"^{re.escape(why) if exact else why}$")
        self.assertEqual(said_of(budget, "refused"), [said[1]])

    def test_sockets(self):
        """a plan whose sockets ask more than the device's limits (net.core.rmem_max and wmem_max, 4 MiB each on the
        duo256m) is refused, whatever the memory. A socket holds what its link carries in two ticks of 25 ms, in
        datagrams of the least MTU, one more and the messages of that time (max_messages_at_once), the kernel charging
        2304 bytes each and a socket asking half what it counts: at 1000 Mbit/s down, 4882 datagrams, one, and 213
        messages (2 x 4 on 12 nodes, 50 uplinks to one down), 5096, 5870592 bytes to receive, over; at 20 up 97, one
        and 213, 358272 to send; at the network's 100 down, 123 messages (five uplinks to one down): 612, 705024, and
        221, 254592"""
        refused, budget = self.check(2, 4, "--nodes", "12", "--node-mem", "100000", "--down-mbit", "1000")
        why = ("a UDP socket's receive buffer asks 5870592 bytes, more than the device's net.core.rmem_max, 4194304 "
               "(the plan's socket_max)")
        self.why(refused, budget, why)
        self.assertIn("sockets: a UDP socket asks at most 5870592 bytes to receive, 358272 to send; DOES NOT FIT: "
                      + why, budget)
        refused, budget = self.check(2, 4, "--nodes", "12", "--node-mem", "100000")
        self.assertIsNone(refused)
        self.assertIn("sockets: a UDP socket asks at most 705024 bytes to receive, 254592 to send; the device's "
                      "net.core.rmem_max 4194304, wmem_max 4194304: fit", budget)

    def test_node_mem_fits(self):
        """--node-mem fits: the least memory the plan's heaviest node fits; on the host too"""
        for G, P, device in ((14, 16, ("--emulate", "duo256m")), (2, 2, ())):
            refused, budget = self.check(G, P, "--node-mem", "fits", device=device)
            self.assertIsNone(refused)
            self.assertRegex(budget, r"fits by 0\.0[0-2] MiB")


if __name__ == "__main__":
    unittest.main()
