"""How long a datagram takes on an emulated link (emulator.measure.link_delay): the two rules of an uplink, netem's and
the simulator's, on the same packets; and a datagram of several frames.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import random
import unittest

from emulator.measure.link_delay import netem_mean_crossed

RATE = 5e6              # a 20 Mbit/s uplink, the time dilated 4 times
SIZE = 1260
SERIAL = SIZE * 8 / RATE
DELAY, JITTER = 0.080, 0.008    # netem draws from DELAY to DELAY + 2 JITTER


def draws(rng, n):
    return [DELAY + 2 * JITTER * rng.random() for _ in range(n)]


def netem_times(packets, rate_bps):
    """When each packet has crossed an uplink as netem shapes it with a rate (sch_netem.c, netem_enqueue).
    packets: [(sent, the delay drawn, bytes, to)] in the order sent, times in seconds."""
    out, last = [], 0.0
    for sent, delay, size, _ in packets:
        last = max(sent + delay, last) + size * 8 / rate_bps
        out.append(last)
    return out


def model_times(packets, rate_bps):
    """The same packets as the simulator's network sends them (simulator/network/network.cpp, send)."""
    out, up, path = [], 0.0, {}
    for sent, delay, size, to in packets:
        up = max(up, sent) + size * 8 / rate_bps
        path[to] = max(up + delay, path.get(to, 0.0))
        out.append(path[to])
    return out


class LinkRules(unittest.TestCase):
    def test_packets_that_never_wait_cross_alike(self):
        packets = [(float(i), d, SIZE, i % 3) for i, d in enumerate(draws(random.Random(1), 50))]
        for a, b in zip(netem_times(packets, RATE), model_times(packets, RATE), strict=True):
            self.assertAlmostEqual(a, b)

    def test_a_burst_is_all_across_at_the_same_time_with_the_draws_reversed(self):
        for seed in range(20):
            rng = random.Random(seed)
            d = draws(rng, rng.randrange(1, 200))
            netem = netem_times([(0.0, x, SIZE, i % 15) for i, x in enumerate(d)], RATE)
            model = model_times([(0.0, x, SIZE, i % 15) for i, x in enumerate(reversed(d))], RATE)
            self.assertAlmostEqual(max(netem), max(model))

    def test_a_packet_of_a_burst_is_within_the_jitters_range_under_both(self):
        for seed in range(20):
            rng = random.Random(100 + seed)
            packets = [(0.0, x, SIZE, i % 15) for i, x in enumerate(draws(rng, rng.randrange(1, 200)))]
            for i, (a, b) in enumerate(zip(netem_times(packets, RATE), model_times(packets, RATE), strict=True)):
                first = (i + 1) * SERIAL + DELAY
                for t in (a, b):
                    self.assertGreaterEqual(t, first - 1e-12)
                    self.assertLessEqual(t, first + 2 * JITTER + 1e-12)

    def test_under_netem_a_packet_waits_for_one_ahead_of_it_to_another_node(self):
        packets = [(0.0, DELAY + 2 * JITTER, SIZE, 0), (0.0, DELAY, SIZE, 1)]
        netem, model = netem_times(packets, RATE), model_times(packets, RATE)
        self.assertAlmostEqual(netem[1], DELAY + 2 * JITTER + 2 * SERIAL)
        self.assertAlmostEqual(model[1], DELAY + 2 * SERIAL)


class SeveralFrames(unittest.TestCase):
    """a datagram of several frames on an idle uplink: when its last frame has crossed, on average"""

    def test_one_frame_takes_its_delay_and_its_bytes(self):
        self.assertAlmostEqual(netem_mean_crossed([1514], 0.022, 0.002, 20e6), 0.022 + 1514 * 8 / 20e6, places=9)
        self.assertAlmostEqual(netem_mean_crossed([1514, 1178], 0.022, 0, 20e6), 0.022 + 2692 * 8 / 20e6, places=9)

    def test_several_frames_wait_for_the_latest_of_their_delays(self):
        sizes, rate, rng = [1514, 1514, 1178], 20e6, random.Random(7)
        n, total = 100000, 0.0
        for _ in range(n):
            total += netem_times([(0.0, rng.uniform(0.020, 0.024), s, 1) for s in sizes], rate)[-1]
        mean = netem_mean_crossed(sizes, 0.022, 0.002, rate)
        self.assertAlmostEqual(mean, total / n, delta=2e-5)
        self.assertGreater(mean, 0.022 + sum(sizes) * 8 / rate + 4e-4)      # later than one delay and the bytes


if __name__ == "__main__":
    unittest.main()
