"""emulator.measure.noise: what each thread of the nodes was used for, and the lines that say it.

docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import unittest

from emulator.measure.noise import noise_lines, thread_use


class Noise(unittest.TestCase):
    def test_our_nodes_are_not_others(self):
        # CPU 1 busy 0.9 of 10 s: three nodes of ours on it used 0.6 s, its burner 0.2 s; others 0.1 s
        use = thread_use({1: 9.0, 2: 5.0}, {0: 2.0, 1: 2.0, 2: 2.0, 3: 4.0}, {0: 1, 1: 1, 2: 1, 3: 2}, {1: 2.0}, 10.0)
        self.assertEqual(use[1], {"busy": 0.9, "nodes": 0.6, "burn": 0.2, "others": 0.1})
        self.assertEqual(use[2], {"busy": 0.5, "nodes": 0.4, "burn": 0.0, "others": 0.1})

    def test_never_below_zero(self):
        self.assertEqual(thread_use({1: 1.0}, {0: 2.0}, {0: 1}, {}, 10.0)[1]["others"], 0.0)

    def test_lines(self):
        noise = [
            {
                "tag": "requests",
                "other_cpu": 0.02,
                "threads": [
                    {
                        "cpu": 1,
                        "busy": 0.9,
                        "nodes": 0.6,
                        "burn": 0.2,
                        "others": 0.1,
                        "sibling": 33,
                        "sibling_nodes": False,
                        "sibling_busy": 0.3,
                    },
                    {
                        "cpu": 2,
                        "busy": 0.5,
                        "nodes": 0.45,
                        "burn": 0.0,
                        "others": 0.05,
                        "sibling": 34,
                        "sibling_nodes": True,
                        "sibling_busy": 0.9,
                    },
                ],
            }
        ]
        lines = noise_lines(noise)
        self.assertIn("mean 2.0%, max 2.0% (requests)", lines[0])
        self.assertIn(
            "per thread of our nodes, others up to 10.0% (CPU 1: busy 90.0%, our nodes 60.0%, burner 20.0%), mean 7.5%",
            lines[1],
        )
        self.assertIn("free of nodes, busy up to 30.0% (CPU 33)", lines[1])
        self.assertEqual(noise_lines([]), [])


if __name__ == "__main__":
    unittest.main()
