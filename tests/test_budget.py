"""A node's memory by the plan (runtime/budget.h) as model-info gives it, and as experiments.run and the analysis take
it: every layout's items add up, the layers are divided as they must be, and a plan that does not fit is refused
before anything starts. Needs build/model-info and the model (skipped otherwise)."""
import tempfile
import unittest
from pathlib import Path

from analysis import layouts
from experiments import BUILD, MODEL
from experiments.run import cli

MIB = 1 << 20
PLE_LAYER = 1                   # the model's PLE layer (its table: 10.7 GiB, in its stage's storage)


def ready(test):
    if not (BUILD / "model-info").exists() or not Path(MODEL).exists():
        test.skipTest("no build/model-info or no model")


class Layouts(unittest.TestCase):
    def setUp(self):
        ready(self)
        self.lay = layouts.budgets(MODEL)

    def test_items_add_up(self):
        """every layout of 1 to 256 nodes: its stages divide the 40 layers, each at least one; running, loading and
        the peak are the sums of their items"""
        self.assertEqual(len(self.lay), sum(min(40, 256 // P) for P in (1, 2, 4, 8, 16)))
        for (G, _), st in self.lay.items():
            self.assertEqual(len(st), G)
            self.assertEqual([s["first"] for s in st], [0] + [s["last"] + 1 for s in st[:-1]])
            self.assertEqual(st[-1]["last"], 39)
            for s in st:
                self.assertLessEqual(s["first"], s["last"])
                self.assertEqual(s["running"], sum(s[k] for k in ("held", "state", "kept", "flight", "graphs",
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
        """with the settings' 14 chunks in flight 14 x 16 and 24 x 8 fit 200 MiB, 13 x 16 does not; with what fits
        in flight 13 x 16 does, at 9 chunks (its stage of four layers; docs/compute.md's Memory). With no memory
        given, the least a layout needs (14 x 16: 171.99 MiB, its lightest division); with 200 MiB, its fastest
        division that fits, here the same"""
        most = {k: max(s["peak"] for s in self.lay[k]) / MIB for k in ((14, 16), (24, 8), (13, 16))}
        self.assertAlmostEqual(most[14, 16], 171.99, places=2)
        self.assertAlmostEqual(most[24, 8], 195.93, places=2)
        self.assertAlmostEqual(most[13, 16], 207.86, places=2)
        fit = layouts.budgets(MODEL, memory_mib=200)
        self.assertEqual([fit[k][0]["chunks"] for k in ((14, 16), (24, 8), (13, 16))], [14, 14, 9])
        self.assertAlmostEqual(max(s["peak"] for s in fit[14, 16]) / MIB, 171.99, places=2)
        self.assertAlmostEqual(max(s["peak"] for s in fit[13, 16]) / MIB, 199.82, places=2)

    def test_in_flight_fits(self):
        """with a node's memory every layout fits it, its chunks in flight cut to what fits, or does not fit even
        with one in flight (and is refused); the fewest nodes that fit 200 MiB: 160, 10 x 16 at two chunks in flight
        (and 20 x 8 at 9, 40 x 4 at 14); then 168, 21 x 8 at the settings' 14; then 176, 11 x 16 at 8 and 22 x 8 at
        14"""
        for mem in (200, 350):
            for (G, P), st in layouts.budgets(MODEL, memory_mib=mem).items():
                most = max(s["peak"] for s in st)
                self.assertTrue(most <= mem * MIB or st[0]["chunks"] == 1, (mem, G, P))
                self.assertLessEqual(st[0]["chunks"], 14)
        fit = layouts.budgets(MODEL, memory_mib=200)
        self.assertEqual(min((G * P, G) for (G, P), st in fit.items() if max(s["peak"] for s in st) <= 200 * MIB),
                         (160, 10))
        self.assertEqual([fit[k][0]["chunks"] for k in ((10, 16), (20, 8), (40, 4), (21, 8), (11, 16), (22, 8))],
                         [2, 9, 14, 14, 8, 14])

    def test_division(self):
        """14 x 16 with 200 MiB: the fastest at a prompt that fits, 2, 3 x 12, 2 (stage 0's PLE layer counts as two
        layers at a chunk, the last stage the lighter with the head's mix); with no memory given, the lightest, the
        same (every stage holds its rows of the head); 24 x 8's PLE layer in a stage of its own"""
        fit = layouts.budgets(MODEL, memory_mib=200)
        self.assertEqual([s["last"] - s["first"] + 1 for s in fit[14, 16]], [2] + [3] * 12 + [2])
        self.assertEqual([s["last"] - s["first"] + 1 for s in self.lay[14, 16]], [2] + [3] * 12 + [2])
        ple = [s for s in self.lay[24, 8] if s["first"] <= PLE_LAYER <= s["last"]]
        self.assertEqual((ple[0]["first"], ple[0]["last"]), (PLE_LAYER, PLE_LAYER))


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
        refused, budget = self.check(14, 16)
        self.assertIsNone(refused)
        self.assertIn("in flight: chunks_in_flight 14, steps_in_flight 16 (the settings')", budget)
        self.assertIn("graphs: what they need, at most the cap (16.00 MiB): the heaviest stage's 32.81 MiB", budget)
        self.assertIn("heaviest stage 1: 171.99 MiB of 200.00: fits by 28.01 MiB", budget)

    def test_refused(self):
        refused, budget = self.check(9, 16)
        self.assertIn("refused before anything started", refused or "")
        self.assertIn("in flight: chunks_in_flight 1, steps_in_flight 8: what fits (the settings' 14, 16)", budget)
        self.assertIn("DOES NOT FIT by 37.37 MiB", budget)

    def test_sockets(self):
        """a plan whose sockets ask more than the device's limits (net.core.wmem_max, 4 MiB on the duo256m) is
        refused, whatever is in flight: at chunk 64 and 2 nodes a shard (2 x 4 shards, 12 nodes; memory enough) a
        UDP socket sends 4678272 bytes; at chunk 8, 715392"""
        refused, budget = self.check(2, 4, "--nodes", "12", "--chunk-len", "64", "--node-mem", "100000")
        why = "a UDP socket's send buffer asks 4678272 bytes, more than the device's net.core.wmem_max, 4194304"
        self.assertIn(why, refused or "")
        self.assertIn("in flight: chunks_in_flight 14, steps_in_flight 16 (the settings')", budget)
        self.assertIn("sockets: a UDP socket asks at most 2165760 bytes to receive, 4678272 to send; DOES NOT FIT: "
                      + why, budget)
        refused, budget = self.check(2, 4, "--nodes", "12", "--node-mem", "100000")
        self.assertIsNone(refused)
        self.assertIn("sockets: a UDP socket asks at most 404352 bytes to receive, 715392 to send; the device's "
                      "net.core.rmem_max 4194304, wmem_max 4194304: fit", budget)

    def test_fits_k(self):
        """--node-mem fits:K: the least memory with which K chunks fit, K taken; on the host too; the settings' 14
        at 14 x 16"""
        for G, P, K, device in ((14, 16, 3, ("--emulate", "duo256m")), (14, 16, 14, ("--emulate", "duo256m")),
                                (2, 2, 1, ())):
            refused, budget = self.check(G, P, "--node-mem", f"fits:{K}", device=device)
            self.assertIsNone(refused)
            taken = "(the settings')" if K == 14 else "what fits (the settings' 14, 16)"
            self.assertIn(f"in flight: chunks_in_flight {K}, steps_in_flight {min(16, 8 * K)}" + (
                " " if K == 14 else ": ") + taken, budget)
            self.assertRegex(budget, r"fits by 0\.0[0-2] MiB")


if __name__ == "__main__":
    unittest.main()
