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
BUDGET_KEYS = ("held", "experts", "kv_cache", "kept", "flight", "graphs", "network", "checkpoints", "scratch",
               "fixed", "pages", "load_buffers", "fixed_loading", "load_pages", "running", "loading", "peak", "read",
               "tables", "chunks", "retention_chunks")     # a stage line's numbers after G, P, its index, first, last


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
                                                                  "network", "checkpoints", "scratch", "fixed",
                                                                  "pages")))
                self.assertEqual(s["loading"], s["held"] + s["load_buffers"] + s["network"] + s["fixed_loading"] +
                                 s["load_pages"])
                # the page tables: a 512th of what the rest maps, and 72 KiB
                self.assertEqual(s["pages"], (s["running"] - s["pages"]) // 512 + (72 << 10))
                self.assertEqual(s["load_pages"], (s["loading"] - s["load_pages"]) // 512 + (72 << 10))
                self.assertEqual(s["peak"], max(s["running"], s["loading"]))
                self.assertLess(s["experts"], s["held"])
                # layer 0's stage stores the token embeddings, the PLE layer's the PLE table
                self.assertEqual(s["tables"] > 0, s["first"] <= PLE_LAYER)

    def test_known(self):
        """with the settings' (a chunk in flight a stage, 16 kept) 14 x 16 fits 200 MiB, 24 x 8 and 13 x 16 do not;
        with what fits in flight 24 x 8 does at 20 of its 24 chunks and 13 x 16 at 9 of its 13 (its stage of four
        layers; docs/compute.md's Memory). Then the prompt's chunks kept, the most up to the settings' 16 that still
        fit: 14 x 16 keeps 16 (187.36 MiB), 24 x 8 one, 13 x 16 one. With no memory given, what a layout needs with the
        settings' (14 x 16: 187.36 MiB, its lightest division); with 200 MiB, its fastest division that fits, here the
        same"""
        most = {k: max(s["peak"] for s in self.layout[k]) / MIB for k in ((14, 16), (24, 8), (13, 16))}
        self.assertAlmostEqual(most[14, 16], 187.36, places=2)
        self.assertAlmostEqual(most[24, 8], 216.11, places=2)
        self.assertAlmostEqual(most[13, 16], 225.74, places=2)
        self.assertEqual({self.layout[k][0]["retention_chunks"] for k in self.layout}, {16})
        fit = budgets(memory_mib=200)
        self.assertEqual([fit[k][0]["chunks"] for k in ((14, 16), (24, 8), (13, 16))], [14, 20, 9])
        self.assertEqual([fit[k][0]["retention_chunks"] for k in ((14, 16), (24, 8), (13, 16))], [16, 1, 1])
        self.assertAlmostEqual(max(s["peak"] for s in fit[14, 16]) / MIB, 187.36, places=2)
        self.assertAlmostEqual(max(s["peak"] for s in fit[24, 8]) / MIB, 199.90, places=2)
        self.assertAlmostEqual(max(s["peak"] for s in fit[13, 16]) / MIB, 199.10, places=2)

    def test_in_flight_fits(self):
        """with a node's memory every layout fits it, its chunks in flight cut to what fits, or does not fit even
        with one in flight (and is refused), never more in flight than its stages; the fewest nodes that fit 200 MiB:
        160, 10 x 16 at three chunks in flight (and 20 x 8 at 11, 40 x 4 at 29); then 168, 21 x 8 at 18; then 176,
        11 x 16 at 9 and 22 x 8 at 19"""
        for mem in (200, 350):
            for (G, P), st in budgets(memory_mib=mem).items():
                most = max(s["peak"] for s in st)
                self.assertTrue(most <= mem * MIB or st[0]["chunks"] == st[0]["retention_chunks"] == 1, (mem, G, P))
                self.assertLessEqual(st[0]["chunks"], G)
                self.assertTrue(1 <= st[0]["retention_chunks"] <= 16, (mem, G, P))
        fit = budgets(memory_mib=200)
        self.assertEqual(min((G * P, G) for (G, P), st in fit.items() if max(s["peak"] for s in st) <= 200 * MIB),
                         (160, 10))
        self.assertEqual([fit[k][0]["chunks"] for k in ((10, 16), (20, 8), (40, 4), (21, 8), (11, 16), (22, 8))],
                         [3, 11, 29, 18, 9, 19])

    def test_division(self):
        """14 x 16 with 200 MiB: the fastest at a prompt that fits, 2, 3 x 12, 2 (stage 0's PLE layer waits at an
        all-reduce more than a layer's six, so a stage of three would pace the prompt; the last stage the lighter with
        the head's mix); with no memory given, the lightest, the same (every stage holds its rows of the head); 24 x
        8's PLE layer in a stage of its own, which reads its table"""
        fit = budgets(memory_mib=200)
        self.assertEqual([s["last"] - s["first"] + 1 for s in fit[14, 16]], [2] + [3] * 12 + [2])
        self.assertEqual([s["last"] - s["first"] + 1 for s in self.layout[14, 16]], [2] + [3] * 12 + [2])
        ple = [s for s in self.layout[24, 8] if s["first"] <= PLE_LAYER <= s["last"]]
        self.assertEqual((ple[0]["first"], ple[0]["last"]), (PLE_LAYER, PLE_LAYER))
        # its stage reads its table (Layout::table_stages): its nodes hold it, ask for its rows and give them, as
        # stage 0's do the embeddings'; a stage that reads none does neither
        st = self.layout[24, 8]
        self.assertEqual(st[1]["network"], st[0]["network"])
        self.assertGreater(st[1]["network"], st[2]["network"])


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
        """14 x 16 on its 225 nodes (one for the coordinator's role): two at most a shard, so a socket's buffers hold
        what goes to two"""
        refused, budget = self.check(14, 16)
        self.assertIsNone(refused)
        self.assertIn("in flight: chunks_in_flight 14, steps_in_flight 16 (the settings')", budget)
        self.assertIn("kept: retention_chunks 16 (the settings')", budget)
        self.assertIn("graphs: what they need, at most the cap (16.00 MiB): the heaviest stage's 20.89 MiB", budget)
        self.assertIn("heaviest stage 1: 193.65 MiB of 200.00: fits by 6.35 MiB", budget)

    def test_kept(self):
        """the prompt's chunks kept (and between its checkpoints) are what fits once the layers are divided and the
        chunks in flight chosen with one kept: 14 x 16 storing five shards (a pushing node's two checkpoints given
        counted) keeps 11 in 200 MiB and one in 190, its 14 in flight and division the same (2, 3 x 12, 2); the
        settings' fewer are taken as they are"""
        for mem, kept, line in ((200, 11, "kept: retention_chunks 11: what fits (the settings' 16)"),
                                (190, 1, "kept: retention_chunks 1: what fits (the settings' 16)")):
            refused, budget = self.check(14, 16, "--store", "5", "--node-mem", str(mem))
            self.assertIsNone(refused)
            self.assertIn("in flight: chunks_in_flight 14, steps_in_flight 16 (the settings')", budget)
            self.assertIn(line, budget)
            self.assertIn({200: "199.88 MiB of 200.00: fits by 0.12", 190: "189.15 MiB of 190.00: fits by 0.85"}[mem],
                          budget)
            self.assertEqual([ln.split()[2] for ln in budget.splitlines() if ln.startswith("stage ")],
                             ["0-1"] + [f"{3 * g - 1}-{3 * g + 1}" for g in range(1, 13)] + ["38-39"], kept)
        refused, budget = self.check(14, 16, "--store", "5", "--set", "retention_chunks=1")
        self.assertIsNone(refused)
        self.assertIn("kept: retention_chunks 1 (the settings')", budget)
        self.assertIn("heaviest stage 1: 189.15 MiB of 200.00: fits by 10.85 MiB", budget)

    def test_refused(self):
        refused, budget = self.check(9, 16)
        self.assertIn("refused before anything started", refused or "")
        self.assertIn("in flight: chunks_in_flight 1, steps_in_flight 8: what fits (the settings' 9, 16)", budget)
        self.assertIn("kept: retention_chunks 1: what fits (the settings' 16)", budget)
        self.assertIn("DOES NOT FIT by 48.46 MiB", budget)

    def test_sockets(self):
        """a plan whose sockets ask more than the device's limits (net.core.wmem_max, 4 MiB on the duo256m) is
        refused, whatever is in flight: at chunk 64 and 2 nodes a shard (2 x 4 shards, 12 nodes; memory enough) a
        UDP socket sends 4678272 bytes; at chunk 8, 715392"""
        refused, budget = self.check(2, 4, "--nodes", "12", "--chunk-len", "64", "--node-mem", "100000")
        why = "a UDP socket's send buffer asks 4678272 bytes, more than the device's net.core.wmem_max, 4194304"
        self.assertIn(why, refused or "")
        self.assertIn("in flight: chunks_in_flight 2, steps_in_flight 16 (the settings')", budget)
        self.assertIn("sockets: a UDP socket asks at most 2165760 bytes to receive, 4678272 to send; DOES NOT FIT: "
                      + why, budget)
        refused, budget = self.check(2, 4, "--nodes", "12", "--node-mem", "100000")
        self.assertIsNone(refused)
        self.assertIn("sockets: a UDP socket asks at most 404352 bytes to receive, 715392 to send; the device's "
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
