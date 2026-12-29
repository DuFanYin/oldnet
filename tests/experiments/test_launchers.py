"""The emulator's config for a run's processes (experiments.run.launchers).

docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from emulator import lifecycle
from emulator.cluster.build import ConfigError
from experiments.run import launchers, options
from experiments.run.host import NodeCpus


class Config(unittest.TestCase):
    def test_no_bandwidth_groups(self):
        """the emulator caps no padded node's memory (the padding charges the device's): a run is brought up with no
        resctrl group (those are for nodes that are not padded, the baseline's) and a burner on each thread, and with a
        storage each in memory, under the run's directory"""
        o = options.parse(["--emulate", "duo256m", "--stages", "14", "--shards-per-stage", "16", "--nodes", "240"])
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.object(lifecycle, "build", side_effect=ConfigError("enough")) as build,
            self.assertRaisesRegex(SystemExit, "experiments.run: the emulator: run240: enough"),
        ):
            share = launchers.HostShare(NodeCpus("1-23", "given"), 200, 8, 0)
            with launchers.launcher_of(o, Path(d), mock.Mock(), [], share):
                pass
        cfg = build.call_args[0][0]
        self.assertEqual(cfg["emulation"], {"dilation": 1, "rdt": False, "burn": True})
        self.assertEqual(cfg["storage"], {"dir": d, "each": "8192K"})


if __name__ == "__main__":
    unittest.main()
