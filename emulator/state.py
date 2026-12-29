"""What is up, as files under runs/emulator-up/: active.json while something is, and in each config's directory the
state of its last bring-up. Whoever finds something up (down, status, exec, verify) knows it by them alone."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from common import ROOT
from emulator.cluster import cluster as clusters
from emulator.cluster.cluster import Cluster

STATE = ROOT / "runs" / "emulator-up"
ACTIVE = STATE / "active.json"


@dataclass(frozen=True)
class State:
    """A bring-up: the config it came from, its directory, when it came up and how long that took, and its cluster"""

    config: str
    run_dir: str
    started: str
    timing_s: dict[str, float]
    cluster: Cluster

    def write(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1))


def read_state(path: Path = ACTIVE) -> State:
    said = json.loads(path.read_text())
    return State(**{**said, "cluster": clusters.of(said["cluster"])})
