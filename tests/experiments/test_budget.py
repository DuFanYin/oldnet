"""A node's memory by the plan (planning/budget.h) as model-info gives it, and as experiments.run takes it: every
layout's items add up, the layers are divided as they must be, and a plan that does not fit is refused before anything
starts. Needs build/model-info and the model (skipped otherwise)."""

import functools
import math
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from common.budget import figures_of, numbers_in, said_of, stage_bytes_of
from experiments import BUILD, MODEL
from experiments.run import MIB, options
from experiments.run.budget import RunBudget, check_budget, logged_of, storage_each, stored_of
from experiments.run.cli import share_of
from experiments.run.host import NodeCpus

PLE_LAYER = 1  # the model's PLE layer (its table: 10.7 GiB, in its stage's storage)
DATAGRAM = 2304  # what the kernel charges a UDP socket for a datagram (runtime/udp_socket.h)


@functools.cache
def budgets(nodes=256, n_ctx=2048, memory_mib=0):
    """model-info --layouts: {(G, P): [a stage's items in bytes, its first and last layer]}, every layout of G stages of
    P nodes, at most `nodes`; a stage's numbers are its heaviest node's; with a node's memory (MiB), of the division it
    gives."""
    out = subprocess.run(
        [str(BUILD / "model-info"), "--layouts", str(MODEL), "--nodes", str(nodes), "--n-ctx", str(n_ctx)]
        + (["--memory", str(memory_mib)] if memory_mib else []),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    lay = {}
    for text in out.split("layout: ")[1:]:  # (a layout's line, then its stages')
        said = numbers_in(text.splitlines()[0])
        lay[said["G"], said["P"]] = stage_bytes_of(text)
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
        the stage: the same on each. Its tables are the sum of what each of the
        protocol's units says it takes at most (max_memory_bytes), and each of those is checked against what the unit
        allocates when it is full (tests/protocol/node/held_memory_test.cpp)"""
        self.assertEqual(len(self.layout), sum(min(40, 256 // P) for P in (1, 2, 4, 8, 16)))
        for (G, _), st in self.layout.items():
            self.assertEqual(len(st), G)
            self.assertEqual([s["first"] for s in st], [0] + [s["last"] + 1 for s in st[:-1]])
            self.assertEqual(st[-1]["last"], 39)
            self.assertEqual({(s["serving"], s["nodes"]) for s in st}, {(st[0]["serving"], st[0]["nodes"])})
            for s in st:
                self.assertLessEqual(s["first"], s["last"])
                self.assertEqual(
                    s["running"],
                    sum(
                        s[k]
                        for k in (
                            "weights",
                            "kv_cache",
                            "kept",
                            "flight",
                            "graphs",
                            "network",
                            "serving",
                            "nodes",
                            "to_storage",
                            "snapshot_install",
                            "scratch",
                            "fixed",
                            "pages",
                        )
                    ),
                )
                self.assertEqual(
                    s["loading"],
                    s["weights"]
                    + s["load_buffers"]
                    + s["network"]
                    + s["nodes"]
                    + s["to_storage"]
                    + s["fixed_loading"]
                    + s["load_pages"],
                )
                # the page tables: a 512th of what the rest maps, and 72 KiB
                self.assertEqual(s["pages"], (s["running"] - s["pages"]) // 512 + (72 << 10))
                self.assertEqual(s["load_pages"], (s["loading"] - s["load_pages"]) // 512 + (72 << 10))
                self.assertEqual(s["peak"], max(s["running"], s["loading"]))
                self.assertLess(s["experts"], s["weights"])
                # layer 0's stage stores the token embeddings, the PLE layer's the PLE table
                self.assertEqual(s["tables"] > 0, s["first"] <= PLE_LAYER)

    def test_known(self):
        """every node holds each layer's hyper-connection mixes and router whole (the network's spec splits only the PLE
        layer's products: planning/step_time.h), so a stage of three layers takes a little over 200 MiB: 14 x 16 needs
        214.52 MiB, 24 x 8 219.87 and 13 x 16 260.89 (its stage of four layers), a memory given or none. The network
        item holds the UDP sockets' buffers (planning/sockets.h, udp_room): in datagrams, what the link carries each way
        in two ticks of 25 ms (488 at 100 Mbit/s down, 97 at 20 up), one more, and the messages of that time
        (max_messages_at_once: 241 on 14 x 16 of a node a shard, whatever the nodes), the datagrams going out twice
        (that wait until the core has sent them). What a node pulls into its storage (HostedShard::max_memory_bytes):
        two ranges on their way of each of as many nodes as its downlink takes uplinks at once (100 / 20: 5), and one
        more come and waiting to be written while one is written, 512 KiB each and what a value held costs, 224 bytes;
        and a bit a range of the largest whole it may pull, stage 0's tables of 12.06 GB, 23004 ranges, 2876 bytes.
        And of snapshots (Snapshots::max_to_storage_bytes) the one that the node saved, which waits to be written and is
        the largest stage's at the most; of the one that it pulls the ranges, the largest's 6 being fewer than those 11,
        and ten values for the logs, each at the most a stage output of 8 tokens: how many they are, and of each its id
        and 32784 bytes. The compute side holds the snapshot that it makes a KV cache from: the stage's KV cache, a
        header of 40 bytes and a number a position"""
        max_peak_mib = {k: max(s["peak"] for s in self.layout[k]) / MIB for k in ((14, 16), (24, 8), (13, 16))}
        self.assertAlmostEqual(max_peak_mib[14, 16], 214.52, places=2)
        self.assertAlmostEqual(max_peak_mib[24, 8], 219.87, places=2)
        self.assertAlmostEqual(max_peak_mib[13, 16], 260.89, places=2)
        self.assertEqual(self.layout[14, 16][0]["network"], ((488 + 1 + 241) + 2 * (97 + 1 + 241)) * DATAGRAM)
        a_range = 512 << 10
        max_ranges = max(-(-s[k] // a_range) for s in self.layout[14, 16] for k in ("weights", "tables"))  # 23004
        snapshots = [s["kv_cache"] + 40 + 4 * 2048 for s in self.layout[14, 16]]
        of_snapshot = -(-max(snapshots) // a_range)  # 6
        self.assertEqual(
            self.layout[14, 16][0]["to_storage"],
            (2 * 5 + 2 - 1 + of_snapshot) * (a_range + 224)
            + (max_ranges + 7) // 8
            + max(snapshots)
            + 2 * 5 * (4 + 8 * (4 + 32784) + 224),
        )
        self.assertEqual([s["snapshot_install"] for s in self.layout[14, 16]], snapshots)
        fit = budgets(memory_mib=200)
        for k in ((14, 16), (24, 8), (13, 16)):
            self.assertEqual(max(s["peak"] for s in fit[k]), max(s["peak"] for s in self.layout[k]))

    def test_at_most_256_nodes(self):
        """of at most 256 nodes no layout fits 200 MiB: 40 x 4 (a layer a stage) takes 0.84 MiB more than there is, 32 x
        8 and 31 x 8 12.02 and 12.06, and those of 16 nodes a stage whose stages are of three layers at most, 16, 15 and
        14 of them, 14.32, 14.41 and 14.52"""
        max_peak_mib = {k: max(s["peak"] for s in st) / MIB for k, st in budgets(memory_mib=200).items()}
        self.assertEqual(
            sorted(max_peak_mib, key=max_peak_mib.get)[:5], [(40, 4), (32, 8), (31, 8), (16, 16), (15, 16)]
        )
        self.assertAlmostEqual(max_peak_mib[40, 4], 200.84, delta=0.006)
        self.assertAlmostEqual(max_peak_mib[16, 16], 214.32, delta=0.006)
        self.assertEqual({k for k in max_peak_mib if max_peak_mib[k] < 200}, set())
        self.assertAlmostEqual(max_peak_mib[14, 16], 214.52, delta=0.006)
        self.assertAlmostEqual(max_peak_mib[32, 8], 212.02, delta=0.006)

    def test_division(self):
        """14 x 16 with 212 MiB: the fastest at a prompt that fits, 2, 3 x 12, 2 (stage 0's PLE layer waits at an
        all-reduce more than a layer's two, so a stage of three would pace the prompt; the last stage the lighter with
        the head's mix); with no memory given, the lightest, the same (every stage holds its rows of the head); 24 x
        8's PLE layer in a stage of its own, which reads its table"""
        fit = budgets(memory_mib=212)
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
        self.assertIn("heaviest stage 19: 175.11 MiB of 200.00: fits by 24.89 MiB", budget)

    def test_storage(self):
        """an emulated node's storage, of a group that takes no snapshots, holds twice what its logs come to, by the
        budget: on 2 x 2, whose stages are of
        20 layers, 0.41 MiB a token at most; on 20 x 16 less than the least it is given does for a short request"""
        none = ("--set", "snapshot_every=0")
        _, budget = self.check(2, 2, "--node-mem", "6144", *none)
        self.assertAlmostEqual(logged_of(budget), 0.4, delta=0.01)
        self.assertEqual(storage_each(31, budget), 26)
        _, budget = self.check(20, 16, *none)
        self.assertEqual([storage_each(n, budget) for n in (23, 182)], [8, 45])

    def test_storage_with_snapshots(self):
        """a group that takes snapshots: the storage holds besides the logs what the budget says bounds the snapshots
        of a request of so many tokens, less than those of a longest one, which are more than one snapshot of a
        stage's whole KV cache for each shard a node stores"""
        _, without = self.check(2, 2, "--node-mem", "6144", "--shards-per-node", "4", "--set", "snapshot_every=0")
        _, budget = self.check(2, 2, "--node-mem", "6144", "--shards-per-node", "4")
        self.assertNotIn("snapshots_bytes", without)
        snapshots = figures_of(budget)["snapshots_bytes"] / MIB
        kv_cache = max(stage["kv_cache"] for stage in stage_bytes_of(budget)) / MIB
        self.assertGreater(snapshots, 4 * kv_cache)
        of_31 = (figures_of(budget)["snapshots_fixed_bytes"] + 31 * figures_of(budget)["snapshots_token_bytes"]) / MIB
        self.assertLess(of_31, snapshots)
        self.assertEqual(storage_each(31, budget), math.ceil(2 * 31 * logged_of(budget) + of_31))
        self.assertEqual(storage_each(31, without), math.ceil(2 * 31 * logged_of(without)))
        self.assertAlmostEqual(stored_of(31, budget), 31 * logged_of(budget) + of_31)

    def test_the_host_is_told_of_the_snapshots_in_the_storages(self):
        """what a run holds of the host at the most has, of each node, its stage's peak and what its storage comes to
        hold: the snapshots too, in a group that takes them"""
        sized = ("--stages", "2", "--shards-per-stage", "2", "--node-mem", "6144", "--shards-per-node", "4")
        holds = {}
        for name, more in (("with", ()), ("without", ("--set", "snapshot_every=0"))):
            _, budget = self.check(2, 2, *sized[4:], *more)
            o = options.parse(["--emulate", "duo256m", *sized, *more])
            share = share_of(o, NodeCpus("1-4", "given"), RunBudget(budget, 6144, (), ""), 31)
            peaks = sum(stage["peak"] for stage in stage_bytes_of(budget)) * o.P * o.N // (o.stages * o.P)
            figures = figures_of(budget)
            snapshots = figures.get("snapshots_fixed_bytes", 0) + 31 * figures.get("snapshots_token_bytes", 0)
            holds[name] = share.holds - peaks, o.N * snapshots, share.storage
        self.assertGreater(holds["with"][1], 0)
        self.assertAlmostEqual(holds["with"][0] - holds["without"][0], holds["with"][1], delta=2)
        self.assertGreater(holds["with"][2], holds["without"][2])

    def test_same_with_less(self):
        """20 x 16 storing five shards: what a node takes is the same whatever its memory, down to the least it fits;
        with less it is refused"""
        for mem, says in ((203, "175.18 MiB of 203.00: fits by 27.82"), (176, "175.18 MiB of 176.00: fits by 0.82")):
            refused, budget = self.check(20, 16, "--shards-per-node", "5", "--node-mem", str(mem))
            self.assertIsNone(refused)
            self.assertIn(says, budget)
            self.assertEqual(
                [ln.split()[2] for ln in budget.splitlines() if ln.startswith("stage ")],
                [f"{2 * g}-{2 * g + 1}" for g in range(20)],
                mem,
            )
        refused, budget = self.check(20, 16, "--shards-per-node", "5", "--node-mem", "175")
        self.why(refused, budget, "the plan's heaviest node takes 175.18 MiB, more than its memory, 175.00 MiB")

    def test_refused(self):
        """9 x 16, a stage of five layers, does not fit, by 120.07 MiB"""
        refused, budget = self.check(9, 16)
        self.why(refused, budget, "the plan's heaviest node takes 320.07 MiB, more than its memory, 200.00 MiB")
        self.assertIn("DOES NOT FIT by 120.07 MiB", budget)

    def test_refused_for(self):
        """a reason of each sort, as the budget says it: a number chosen out of its range, a storage too small, on one
        kind of the nodes' devices alone, a model on one shard; and of two at once the first"""
        for G, P, said, why in (
            (
                2,
                2,
                ["--set", "failure_timeout_ms=1000"],
                r"failure_timeout_ms: a timeout of 1000 ms is less than the \d+ ms that leave .*",
            ),
            (
                2,
                2,
                ["--set", "refresh_interval_ms=10"],
                r"refresh_interval_ms: a refresh interval of 10 ms is less than the 73 ms an answer takes",
            ),
            (
                2,
                2,
                ["--set", "refresh_interval_ms=3900", "--set", "failure_timeout_ms=4000"],
                r"failure_timeout_ms: a timeout of 4000 ms is less than the \d+ ms that leave .*",
            ),
            (
                2,
                2,
                ["--kind", "old:3:storage-gb=1"],
                r"device old \(nodes 3\): node 3's storage holds [\d.]+ GB .* than the device's storage, 1.00 GB",
            ),
            (1, 1, [], "a layout of 1 shard: .*"),
        ):
            self.why(*self.check(G, P, *said, "--node-mem", "20000"), why, exact=False)
        self.why(
            *self.check(2, 2, "--node-mem", "100", "--set", "refresh_interval_ms=10"),
            r"the plan's heaviest node takes .* MiB, more than its memory, 100.00 MiB",
            exact=False,
        )

    def test_failure_timeout(self):
        """where nodes gossip seldom, a live node's news gets older than the default failure timeout allows: the run's
        plan says a longer one. One that --set gives is kept, and refused"""
        seldom = ("--node-mem", "20000", "--set", "gossip_interval_ms=2000")
        refused, budget = self.check(2, 2, *seldom)
        self.assertIsNone(refused)
        f = figures_of(budget)
        self.assertGreater(f["F_ms"], 4000)
        self.assertAlmostEqual(f["F_ms"], f["F_least_ms"], delta=1)  # (the least, in whole ms)
        self.assertIn(f"plan: set failure_timeout_ms {f['F_ms']:.0f}\n", budget)
        self.why(
            *self.check(2, 2, *seldom, "--set", "failure_timeout_ms=4000"),
            r"failure_timeout_ms: a timeout of 4000 ms is less than the \d+ ms that leave .*",
            exact=False,
        )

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
        why = (
            "a UDP socket's receive buffer asks 5870592 bytes, more than the device's net.core.rmem_max, 4194304 "
            "(the plan's socket_max)"
        )
        self.why(refused, budget, why)
        self.assertIn(
            "sockets: a UDP socket asks at most 5870592 bytes to receive, 358272 to send; DOES NOT FIT: " + why, budget
        )
        refused, budget = self.check(2, 4, "--nodes", "12", "--node-mem", "100000")
        self.assertIsNone(refused)
        self.assertIn(
            "sockets: a UDP socket asks at most 705024 bytes to receive, 254592 to send; the device's "
            "net.core.rmem_max 4194304, wmem_max 4194304: fit",
            budget,
        )

    def test_node_mem_fits(self):
        """--node-mem fits: the least memory the plan's heaviest node fits; on the host too"""
        for G, P, device in ((14, 16, ("--emulate", "duo256m")), (2, 2, ())):
            refused, budget = self.check(G, P, "--node-mem", "fits", device=device)
            self.assertIsNone(refused)
            self.assertRegex(budget, r"fits by 0\.0[0-2] MiB")


if __name__ == "__main__":
    unittest.main()
