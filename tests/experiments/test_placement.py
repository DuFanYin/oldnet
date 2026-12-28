"""experiments.run's placement on made-up CPU topologies: place(), the run's own CPUs.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import math
import unittest

from common.ranges import parse_list
from emulator.cluster.placement import order
from experiments.run.placement import calibration_core, place, runner_cpus


def host64():
    """{cpu: (ccd, core)} of a host like this one: 32 cores in 4 CCDs of 8, cpu c and c + 32 on core c"""
    return {c: ((c % 32) // 8, c % 32) for c in range(64)}


def stages(N, S, P):
    out = {}
    for n in range(N):
        out.setdefault((n % S) // P, []).append(n)
    return out


class Place(unittest.TestCase):
    def check(self, cpus, N, S, P, requesters):
        spread = order(cpus, host64(), "spread")
        thread, max_per_thread = place(spread, N, S, P, requesters)
        n = N + requesters
        self.assertEqual(len(thread), n)
        self.assertTrue(set(thread) <= set(cpus))
        for t in cpus:
            self.assertLessEqual(thread.count(t), math.ceil(n / len(cpus)), f"thread {t} over its room")
        if n > len(cpus):
            self.assertEqual(thread[N:], [spread[(N + k) % len(cpus)] for k in range(requesters)])
        worst = 0
        for g, ns in stages(N, S, P).items():
            on = {}
            for i in ns:
                on[thread[i]] = on.get(thread[i], 0) + 1
            self.assertLessEqual(max(on.values()), math.ceil(len(ns) / len(cpus)), f"stage {g} unevenly spread")
            worst = max(worst, max(on.values()))
        self.assertEqual(max_per_thread, worst)
        return thread, max_per_thread

    def test_seven_threads_one_per_core(self):
        # 240 nodes of 14 stages of 16 and a requester on 7 threads: 35 processes a thread at most
        thread, max_per_thread = self.check(parse_list("1-7"), 240, 224, 16, 1)
        self.assertEqual(max(thread.count(t) for t in range(1, 8)), 35)
        self.assertEqual(max_per_thread, 5)       # stage 0: 32 nodes on 7 threads

    def test_twenty_three_threads_512_nodes(self):
        _, max_per_thread = self.check(parse_list("1-23"), 512, 224, 16, 4)
        self.assertEqual(max_per_thread, 3)       # stages 0-3: 48 nodes on 23 threads

    def test_fewer_than_threads(self):
        # one process a thread, in the spread order: one thread of every core first
        self.assertEqual(place(order(parse_list("1-3,33-35"), host64(), "spread"), 4, 2, 1, 1), ([1, 2, 3, 33, 34], 1))


class Sizes(unittest.TestCase):
    def test_runner_cpus(self):
        core_of = host64()
        container = parse_list("0-7,32-39")
        self.assertEqual(runner_cpus(container, parse_list("1-7"), core_of), [0, 32])
        self.assertEqual(runner_cpus(container, container, core_of), [])

    def test_calibration_core(self):
        sib = {8: 40, 9: 41, 10: 42}
        # the quietest core by the busier of its threads; a busy other thread rules a core out
        seen = {8: 0.01, 40: 0.5, 9: 0.04, 41: 0.03, 10: 0.0, 42: 0.05}
        self.assertEqual(calibration_core([8, 9, 10], seen, sib, 0.1), 9)
        self.assertIsNone(calibration_core([8, 9], {8: 0.0, 40: 0.2, 9: 0.3, 41: 0.0}, sib, 0.1))
        self.assertEqual(calibration_core([8], {}, {8: None}, 0.1), 8)      # no other thread, nothing seen


if __name__ == "__main__":
    unittest.main()
