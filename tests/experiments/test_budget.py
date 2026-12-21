"""A node's memory by the plan (runtime/node/budget.h) as model-info gives it, and as experiments.run takes it: every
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
# a stage line's numbers after G, P, its index, first, last
BUDGET_KEYS = ("held", "experts", "kv_cache", "kept", "flight", "graphs", "network", "checkpoints", "nodes",
               "scratch", "fixed", "pages", "load_buffers", "fixed_loading", "load_pages", "running", "loading",
               "coordinator", "holding", "peak", "read", "tables", "chunks", "retention_chunks")


@functools.cache
def budgets(nodes=256, n_ctx=2048, memory_mib=0):
    """model-info --layouts: {(G, P): [a stage's {"first", "last", and BUDGET_KEYS in bytes}]}, every layout of G
    stages of P nodes, at most `nodes`; a stage's numbers are its heaviest node's. With a node's memory (MiB), the
    chunks in flight and kept are the most that fit it."""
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
        the peak are the sums of their items"""
        self.assertEqual(len(self.layout), sum(min(40, 256 // P) for P in (1, 2, 4, 8, 16)))
        for (G, _), st in self.layout.items():
            self.assertEqual(len(st), G)
            self.assertEqual([s["first"] for s in st], [0] + [s["last"] + 1 for s in st[:-1]])
            self.assertEqual(st[-1]["last"], 39)
            for s in st:
                self.assertLessEqual(s["first"], s["last"])
                self.assertEqual(s["running"], sum(s[k] for k in ("held", "kv_cache", "kept", "flight", "graphs",
                                                                  "network", "checkpoints", "nodes", "scratch",
                                                                  "fixed", "pages")))
                self.assertEqual(s["loading"], s["held"] + s["load_buffers"] + s["network"] + s["nodes"] +
                                 s["fixed_loading"] + s["load_pages"])
                # holding a request's coordinator, off its shard: no KV cache, graphs nor scratch, the coordinator
                hold = sum(s[k] for k in ("held", "kept", "flight", "checkpoints", "network", "nodes", "coordinator",
                                          "fixed"))
                self.assertEqual(s["holding"], hold + hold // 512 + (72 << 10))
                # the page tables: a 512th of what the rest maps, and 72 KiB
                self.assertEqual(s["pages"], (s["running"] - s["pages"]) // 512 + (72 << 10))
                self.assertEqual(s["load_pages"], (s["loading"] - s["load_pages"]) // 512 + (72 << 10))
                self.assertEqual(s["peak"], max(s["running"], s["loading"], s["holding"]))
                self.assertTrue(0 < s["nodes"] < MIB and 0 < s["coordinator"] < 4 * MIB,
                                (G, s["nodes"], s["coordinator"]))
                self.assertLess(s["experts"], s["held"])
                # layer 0's stage stores the token embeddings, the PLE layer's the PLE table
                self.assertEqual(s["tables"] > 0, s["first"] <= PLE_LAYER)

    def test_known(self):
        """every node holds each layer's hyper-connection mixes and router whole (the network's spec splits only the
        PLE layer's products: model/costs/splits.h), so a stage of three layers does not fit 200 MiB with the settings'
        (a chunk in flight a stage, 16 kept): 14 x 16 needs 206.10 MiB, 24 x 8 220.29 and 13 x 16 253.63 (its stage of
        four layers); with what fits in flight 14 x 16 does with all 14 of its chunks, keeping 7 of the prompt's (the
        most up to the settings' 16 that still fit), 24 x 8 at 8 of its 24 keeping one, and 13 x 16 not even with one.
        With no memory given, what a layout needs with the settings' (its lightest division); with 200 MiB, its fastest
        division that fits. The network item holds the UDP sockets' buffers (protocol/link.h, datagram_room): what may
        come at once (a chunk's input from the stage before as its P partial sums, the handoff joining the all-reduce,
        and the link down's window at the longest round trip, twice trip_ms as a run's plan derives it from the link:
        settings.cpp, derive_times, and a chunk's rows of the tables, which any node may come to ask) and two segments
        of the link up, whatever the nodes; and a shard's ranges pulled and given, two at a time (runtime/node/budget.h,
        network_bound); on a stage that reads tables, its rows pulled and given (rows_bound)"""
        most = {k: max(s["peak"] for s in self.layout[k]) / MIB for k in ((14, 16), (24, 8), (13, 16))}
        self.assertAlmostEqual(most[14, 16], 206.10, places=2)
        self.assertAlmostEqual(most[24, 8], 220.29, places=2)
        self.assertAlmostEqual(most[13, 16], 253.63, places=2)
        self.assertEqual({self.layout[k][0]["retention_chunks"] for k in self.layout}, {16})
        fit = budgets(memory_mib=200)
        self.assertEqual([fit[k][0]["chunks"] for k in ((14, 16), (24, 8), (13, 16))], [14, 8, 1])
        self.assertEqual([fit[k][0]["retention_chunks"] for k in ((14, 16), (24, 8), (13, 16))], [7, 1, 1])
        self.assertAlmostEqual(max(s["peak"] for s in fit[14, 16]) / MIB, 199.90, places=2)
        self.assertAlmostEqual(max(s["peak"] for s in fit[24, 8]) / MIB, 199.66, places=2)
        self.assertAlmostEqual(max(s["peak"] for s in fit[13, 16]) / MIB, 229.29, places=2)

    def test_in_flight_fits(self):
        """with a node's memory every layout fits it, its chunks in flight cut to what fits, or does not fit even
        with one in flight (and is refused), never more in flight than its stages; the fewest nodes that fit 200 MiB:
        160, 40 x 4 at 35 chunks in flight (a layer a stage); then 168, 21 x 8 at 6; then 176, 22 x 8 at 8"""
        for mem in (200, 350):
            for (G, P), st in budgets(memory_mib=mem).items():
                most = max(s["peak"] for s in st)
                self.assertTrue(most <= mem * MIB or st[0]["chunks"] == st[0]["retention_chunks"] == 1, (mem, G, P))
                self.assertLessEqual(st[0]["chunks"], G)
                self.assertTrue(1 <= st[0]["retention_chunks"] <= 16, (mem, G, P))
        fit = budgets(memory_mib=200)
        fitting = sorted((G * P, G) for (G, P), st in fit.items() if max(s["peak"] for s in st) <= 200 * MIB)
        self.assertEqual(fitting[:3], [(160, 40), (168, 21), (176, 22)])
        self.assertEqual([fit[k][0]["chunks"] for k in ((40, 4), (21, 8), (22, 8))], [35, 6, 8])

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
        # its stage reads its table (Layout::table_stages): its nodes hold it, ask for a step's rows and give them, as
        # stage 0's do the embeddings': four chunks' rows of their table more than a stage that reads none (two pulled,
        # protocol::rows_reads_most read for others), 8 tokens of 2176 bytes (a row of the embeddings) and of 1152 (16
        # rows of the PLE table)
        st = self.layout[24, 8]
        self.assertEqual(st[0]["network"] - st[2]["network"], 4 * 8 * 2176)
        self.assertEqual(st[1]["network"] - st[2]["network"], 4 * 8 * 1152)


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
        """20 x 16 on its 321 nodes (one for the coordinator's role): the PLE layer's products split, the mixes whole"""
        refused, budget = self.check(20, 16)
        self.assertIsNone(refused)
        self.assertIn("splits: ple", budget)
        self.assertIn("in flight: chunks_in_flight 20, steps_in_flight 16 (the settings')", budget)
        self.assertIn("kept: retention_chunks 16 (the settings')", budget)
        self.assertIn("graphs: what they need, at most the cap (16.00 MiB): the heaviest stage's 14.57 MiB", budget)
        self.assertIn("heaviest stage 19: 173.84 MiB of 200.00: fits by 26.16 MiB", budget)

    def test_kept(self):
        """the prompt's chunks kept (and between its checkpoints) are what fits once the layers are divided and the
        chunks in flight chosen with one kept: 20 x 16 storing five shards (a pushing node's two checkpoints given
        counted) keeps 15 of the settings' 16 in 184.5 MiB, its 20 in flight; in 174.5 only 17 fit in flight with one
        kept, and only that one is; the division the same (two layers a stage); the settings' fewer are taken as they
        are"""
        for mem, flight, kept, peak in (
                (184.5, "chunks_in_flight 20, steps_in_flight 16 (the settings')",
                 "retention_chunks 15: what fits (the settings' 16)", "184.35 MiB of 184.50: fits by 0.15"),
                (174.5, "chunks_in_flight 17, steps_in_flight 16: what fits (the settings' 20, 16)",
                 "retention_chunks 1: what fits (the settings' 16)", "174.18 MiB of 174.50: fits by 0.32")):
            refused, budget = self.check(20, 16, "--store", "5", "--node-mem", str(mem))
            self.assertIsNone(refused)
            self.assertIn("in flight: " + flight, budget)
            self.assertIn("kept: " + kept, budget)
            self.assertIn(peak, budget)
            self.assertEqual([ln.split()[2] for ln in budget.splitlines() if ln.startswith("stage ")],
                             [f"{2 * g}-{2 * g + 1}" for g in range(20)], mem)
        refused, budget = self.check(20, 16, "--store", "5", "--set", "retention_chunks=1")
        self.assertIsNone(refused)
        self.assertIn("kept: retention_chunks 1 (the settings')", budget)
        self.assertIn("heaviest stage 19: 176.46 MiB of 200.00: fits by 23.54 MiB", budget)

    def test_refused(self):
        refused, budget = self.check(9, 16)
        self.assertIn("refused before anything started", refused or "")
        self.assertIn("in flight: chunks_in_flight 1, steps_in_flight 8: what fits (the settings' 9, 16)", budget)
        self.assertIn("kept: retention_chunks 1: what fits (the settings' 16)", budget)
        self.assertIn("DOES NOT FIT by 99.57 MiB", budget)

    def test_sockets(self):
        """a plan whose sockets ask more than the device's limits (net.core.rmem_max and wmem_max, 4 MiB each on the
        duo256m) is refused, whatever is in flight: at chunk 64 (2 x 4 shards, 12 nodes; memory enough) a UDP socket
        receives 6997248 bytes (a chunk's values that come unasked, its link down's window of what it asked in pieces, a
        chunk's rows of the tables and the small messages), over; it sends 52992 (two segments of its link up, at any
        layout); at chunk 8, 1528704 and 52992"""
        refused, budget = self.check(2, 4, "--nodes", "12", "--chunk-len", "64", "--node-mem", "100000")
        why = "a UDP socket's receive buffer asks 6997248 bytes, more than the device's net.core.rmem_max, 4194304"
        self.assertIn(why, refused or "")
        self.assertIn("in flight: chunks_in_flight 2, steps_in_flight 16 (the settings')", budget)
        self.assertIn("sockets: a UDP socket asks at most 6997248 bytes to receive, 52992 to send; DOES NOT FIT: "
                      + why, budget)
        refused, budget = self.check(2, 4, "--nodes", "12", "--node-mem", "100000")
        self.assertIsNone(refused)
        self.assertIn("sockets: a UDP socket asks at most 1528704 bytes to receive, 52992 to send; the device's "
                      "net.core.rmem_max 4194304, wmem_max 4194304: fit", budget)

    def test_fits_k(self):
        """--node-mem fits:K: the least memory with which K chunks fit, K taken and one chunk kept; on the host too;
        the settings' one a stage"""
        for G, P, K, device in ((14, 16, 3, ("--emulate", "duo256m")), (14, 16, 14, ("--emulate", "duo256m")),
                                (2, 2, 1, ())):
            refused, budget = self.check(G, P, "--node-mem", f"fits:{K}", device=device)
            self.assertIsNone(refused)
            taken = "(the settings')" if K == G else f"what fits (the settings' {G}, 16)"
            self.assertIn(f"in flight: chunks_in_flight {K}, steps_in_flight {min(16, 8 * K)}" + (
                " " if K == G else ": ") + taken, budget)
            self.assertIn("kept: retention_chunks 1: what fits (the settings' 16)", budget)
            self.assertRegex(budget, r"fits by 0\.0[0-2] MiB")


if __name__ == "__main__":
    unittest.main()
