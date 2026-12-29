"""What a run saw of itself, for its report: seen.json, beside the files its processes wrote. All that the report takes
of the run that is not in those files is a field here, so that it is written the same of a run that just ended and of
one that ended before."""

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from common import line


@dataclass(frozen=True)
class Seen:
    """What the run was: its command line, its layout, each request's prompt as it was said, the device emulated ("": on
    the host), whether its requests had to stop, each cut's two sides as they were said.

    What it did and saw: its events (common.line), the requests' time (s), the faults that never happened (when, what,
    which); the nodes that ended by themselves, that were killed for memory, that did not write their counts when asked;
    how often the container itself was out of memory; a node's most processes and threads at once; what the nodes held
    of the requests once they were done (Run.wait_for_release); by node how often its process was started; the nodes'
    memory (MemoryWatch.state), the network's readings (NetworkReadings.summary; None on the host), the host's noise
    (HostNoise), and the lines it printed meanwhile."""

    command: str
    stages: int
    shards_per_stage: int
    nodes: int
    prompts: list[str]
    emulate: str
    stops: bool
    cuts: list[str]
    events: list[dict[str, Any]]
    took: float
    pending: list[tuple[float, str, int]]
    crashed: list[int]
    oom: list[int]
    unanswered: list[int]
    container_oom: int
    tasks: int
    left: dict[str, Any]
    started: list[tuple[int, int]]
    memory: dict[str, Any]
    network: dict[str, Any] | None
    noise: list[dict[str, Any]]
    lines: list[str]


def save(seen: Seen, d: Path) -> None:
    (d / "seen.json").write_text(json.dumps(asdict(seen), indent=1))


def load(d: Path) -> Seen | None:
    """The run's of directory d; None when it has none, or one of another form than this program's: of other fields, or
    whose processes wrote their events otherwise (line.VERSION)"""
    path = d / "seen.json"
    said = json.loads(path.read_text()) if path.exists() else {}
    if said.keys() != {f.name for f in fields(Seen)}:
        return None
    first: dict[str, Any] = next(iter(said["events"]), {})
    return Seen(**said) if (first.get("e"), first.get("version")) == ("run", line.VERSION) else None
