"""The checks' histograms (emulator.validate.common), in emulated time.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import unittest

from emulator.validate.common import hist_merge, hist_stats
from emulator.validate.network import scaled


class EmulatedTime(unittest.TestCase):
    def test_a_histogram_in_emulated_time(self):
        h = hist_merge([{"b": [[100, 3], [400, 1]], "over": 0, "max_us": 400.5, "count": 4, "sum_us": 700.0}])
        wall = hist_stats(h)
        self.assertEqual(scaled(wall, 1), {k: (v if k == "count" else round(v, 1)) for k, v in wall.items()})
        self.assertEqual(scaled(wall, 4), {"count": 4, "mean": 43.8, "p50": 25.0, "p90": 100.0, "p99": 100.0,
                                           "p999": 100.0, "max": 100.1})


if __name__ == "__main__":
    unittest.main()
