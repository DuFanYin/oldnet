"""experiments.run's readers of the nodes' and requesters' files: the counts lines, the shards loaded, the memory's
lines, a requester's tokens and when they came, and a token's time from the counts.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import tempfile
import unittest
from pathlib import Path

from common import line
from common.budget import stage_bytes_of
from emulator.measure.noise import noise_lines
from experiments.run import MIB
from experiments.run.logs import counts_of, counts_time, shards_loaded
from experiments.run.memory import memory_lines
from experiments.run.report import step_times, summary_of

NET = (
    "   227.991 node 0: counts net in_udp=9578 in_bytes=46398024 out_udp=9831 out_bytes=15074956 lost=0 "
    "lost_at_buffer=0"
)
PROTOCOL = (
    "   227.991 node 0: counts protocol moves=0 datagrams_in=9578 "
    "datagrams_out=9831 bytes_out=15074956 pieces_in=8211 pieces_unused=40"
)
STEPS = (
    "   227.991 node 0: counts steps decode_steps=63 decode_compute_ns=10448000000 decode_allreduce_ns=3157000000 "
    "decode_cpu_ns=0 decode_late_ns=0 prompt_steps=1 prompt_tokens=7 prompt_compute_ns=277000000 "
    "prompt_allreduce_ns=338000000 prompt_cpu_ns=0 prompt_late_ns=0 graphs_kept=3"
)


def counts(log):
    return counts_of(line.read_all(log))


def when(log):
    return counts_time(line.read_all(log))


class Counts(unittest.TestCase):
    def test_as_named(self):
        c = counts("\n".join([NET, PROTOCOL, STEPS]))
        self.assertEqual(c["out_bytes"], 15074956)
        self.assertEqual((c["pieces_in"], c["pieces_unused"]), (8211, 40))
        self.assertEqual((c["decode_steps"], c["decode_compute_ns"], c["prompt_tokens"]), (63, 10448000000, 7))
        self.assertEqual(list(c)[:2], ["in_udp", "in_bytes"])  # in the order written
        self.assertNotIn("pieces_in", counts(STEPS))

    def test_not_counts(self):
        broken = PROTOCOL.replace("moves=0", "moves=x")  # cut or garbled: not a counts line
        self.assertEqual(counts(broken), {})
        self.assertIsNone(when(broken))

    def test_the_last_lines(self):
        older = STEPS.replace("decode_steps=63", "decode_steps=10").replace("227.991", "100.000")
        log = "\n".join([older, "   150.000 node 0: something else", NET.replace("227.991", "160.000"), STEPS])
        self.assertEqual(counts(log)["decode_steps"], 63)
        self.assertEqual(when(log), 227.991)
        self.assertEqual(when(older), 100.0)
        self.assertIsNone(when(NET))  # the steps line is the last of them
        restarted = "\n".join([STEPS, older])  # its last process's
        self.assertEqual(counts(restarted)["decode_steps"], 10)

    def test_shards(self):
        log = (
            '     1.000 node 226: loaded shard=2 first=0 last=1 head_lo=0 head_hi=0 bytes=118111601 rows="nowhere" '
            "s=36.200\n"
            "     2.000 node 226: ready shard=2\n"
            '    50.000 node 226: loaded shard=119 first=0 last=1 head_lo=0 head_hi=0 bytes=0 rows="remote" '
            "s=0.500\n"
        )
        self.assertEqual(
            [(q, s, round(gib, 2)) for q, s, gib in shards_loaded(line.read_all(log))],
            [(2, 36.2, 0.11), (119, 0.5, 0.0)],
        )


class Memory(unittest.TestCase):
    # what a MemoryWatch saw: two nodes when all were ready (pids 100 and 101), and node 1 restarted during the
    # run (pid 200). Of each process the most of its peak, resident, anonymous, socket and kernel memory, of those
    # three at one look, of its file pages and the dirty among them, MiB
    MAX_MEMORY = {
        (0, 100): (150, 149, 140, 2, 1, 143, 0, 0),
        (1, 101): (118, 118, 111, 0, 0.5, 111.5, 0, 0),
        (1, 200): (130, 130, 120, 1, 1, 122, 0, 0),
    }
    STATE = {
        "most": [[i, pid, [round(x * MIB) for x in v]] for (i, pid), v in MAX_MEMORY.items()],
        "first": [[0, 100, 117 * MIB], [1, 101, 118 * MIB], [1, 200, 130 * MIB]],
        "reset": [100, 101],
        "cg_peak": [],
        "cg_stall": [],
        "cgroups": True,
    }

    def test_lines(self):
        lines = memory_lines(self.STATE, 1, 2)
        self.assertIn("  memory, process peak: the most 150.0 MiB (node 0, stage 0), median 150.0", lines)
        self.assertIn(
            "  memory, anonymous + socket + kernel at one look: the most 143.0 MiB (node 0, stage 0), median 143.0",
            lines,
        )
        self.assertIn("  memory once loaded (resident at the first look): 117.0-118.0 MiB", lines)
        self.assertIn(
            "  memory of node 1 started during the run (pid 200, its shard's read included): peak "
            "130.0 MiB, anonymous 120.0, socket 1.0",
            lines,
        )

    def test_budget(self):
        """what programs read of a budget's text, a line a stage; the table is for people, and a budget that has it
        alone (an older run's) says nothing"""
        table = (
            "# stage layers  weights  running  loading(+buffers +fixed)  peak  (MiB)\n"
            "stage 0 0-39  100.00  150.00  140.00 (10.00 3.00)  150.00\n"
            "heaviest stage 0: 150.00 MiB of 200.00: fits by 50.00 MiB\n"
        )
        b = stage_bytes_of(
            table + f"stage_bytes: stage 0 first 0 last 39 running {150 * MIB} loading {140 * MIB} "
            f"peak {150 * MIB}\nfigures: F_ms 4000\n"
        )
        self.assertEqual(
            b, [{"stage": 0, "first": 0, "last": 39, "running": 150 * MIB, "loading": 140 * MIB, "peak": 150 * MIB}]
        )
        self.assertEqual(stage_bytes_of(table), [])
        lines = memory_lines(self.STATE, 1, 2, b)
        self.assertIn(
            "  memory against the budget (budget.txt), the least margin: anonymous + socket + kernel at one "
            "look against running, 7.0 MiB (node 0, stage 0: 143.0 of 150.0)",
            lines,
        )
        st = {
            "most": [[0, 100, [MIB] * 8]],
            "first": [[0, 100, MIB]],
            "reset": [100],
            "cg_peak": [[0, 151 * MIB]],
            "cg_stall": [],
            "cgroups": True,
        }
        self.assertTrue(
            memory_lines(st, 1, 1, b)[-1].endswith(
                "; the cgroup's peak against the peak, -1.0 MiB (node 0, stage 0: 151.0 of 150.0)"
            )
        )
        # an emulated node's storage is in memory, and its pages are in the cgroup's peak
        self.assertTrue(
            memory_lines(st | {"storage": 4 * MIB}, 1, 1, b)[-1].endswith(
                "; the cgroup's peak against the peak and its storage, whose pages are the cgroup's (4 MiB at the "
                "most), 3.0 MiB (node 0, stage 0: 151.0 of 154.0)"
            )
        )

    def test_cgroups(self):
        st = {
            "most": [[0, 100, [MIB] * 8]],
            "first": [[0, 100, MIB]],
            "reset": [100],
            "cg_peak": [[0, 3 * MIB], [1, None]],
            "cg_stall": [[0, 2, 1500000]],
            "cgroups": True,
        }
        lines = memory_lines(st, 1, 1)
        self.assertIn(
            "  memory, the cgroup's peak since it was made (the shard's read included): the most 3.0 MiB "
            "(node 0, stage 0)",
            lines,
        )
        self.assertTrue(any("reached memory.max: 1 of 1 (the most 2 times)" in x and "1.5 s" in x for x in lines))


class Requesters(unittest.TestCase):
    def test_summary_of(self):
        """a requester's events are when it started to ask, and each token as it came"""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "requester0.log").write_text(
                "\n".join(
                    [
                        line.write(10.0, "requester 4", "request", requester=4, tokens=4, prompt=7),
                        *(
                            line.write(t, "requester 4", "token", requester=4, request=1, n=n, value=n + 4)
                            for n, t in enumerate((10.1, 10.2, 10.5, 10.6), 1)
                        ),
                        line.write(10.6, "requester 4", "done", requester=4, request=1, tokens=4),
                        "    11.000 requester 4: the nodes know of a later request of requester 4",
                    ]
                )
                + "\n"
            )
            s = summary_of(d, 0, [5, 6, 9, 8])
            self.assertEqual((s.same, s.first_diff, s.count), (False, 2, 4))
            self.assertEqual((s.start, s.came), (10.0, [10.1, 10.2, 10.5, 10.6]))
            self.assertEqual((round(s.first_ms, 6), round(s.pause_ms, 6), s.pause_at), (100.0, 300.0, 2))
            self.assertAlmostEqual(s.rate, 3 / 0.5)
            none = summary_of(d, 1, [])  # a requester that never started
            self.assertEqual((none.same, none.start, none.came, none.first_ms), (True, None, [], None))


class StepTimes(unittest.TestCase):
    def test_per_token(self):
        late = counts(STEPS.replace("decode_late_ns=0", "decode_late_ns=500000000"))
        lines = step_times({0: late, 1: counts(STEPS)}, 1, 2)
        self.assertIn("computing 0.17 s, at all-reduces 0.05 s", lines[0])  # 10.448 / 63, 3.157 / 63
        self.assertIn("computing 0.04 s, at all-reduces 0.05 s", lines[1])  # 0.277 / 7, 0.338 / 7
        self.assertIn("0.50 s of 21.4 s computing (2.33%)", lines[2])


class Siblings(unittest.TestCase):
    """the run's record of the other thread of each node thread's core (HostNoise's): flagged above 10% busy"""

    @staticmethod
    def thread(cpu, sibling_busy, sibling_nodes=False):
        return {
            "cpu": cpu,
            "busy": 0.5,
            "nodes": 0.05,
            "burn": 0.45,
            "others": 0.0,
            "sibling": cpu + 32,
            "sibling_nodes": sibling_nodes,
            "sibling_busy": sibling_busy,
        }

    def test_flagged(self):
        noise = [
            {
                "tag": "requests",
                "other_cpu": 0.01,
                "threads": [
                    self.thread(1, 0.02),
                    self.thread(2, 0.23),
                    self.thread(3, 0.11),
                    self.thread(4, 0.10),
                    self.thread(5, 0.9, sibling_nodes=True),
                ],
            }
        ]
        lines = noise_lines(noise)
        flagged = [x for x in lines if "over 10% on the core's other thread" in x]
        self.assertEqual(len(flagged), 1)
        self.assertIn("of 2 of 5 node threads", flagged[0])  # 10% is not over; a node's sibling apart
        self.assertIn("CPU 2 (34 23%), CPU 3 (35 11%)", flagged[0])

    def test_idle(self):
        noise = [{"tag": "requests", "other_cpu": 0.01, "threads": [self.thread(1, 0.0), self.thread(2, 0.05)]}]
        self.assertFalse([x for x in noise_lines(noise) if "core's other thread of" in x])


if __name__ == "__main__":
    unittest.main()
