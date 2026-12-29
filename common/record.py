"""What the programs leave under runs/: their directories, which belong to the repository's owner though the container
runs as root, the code's version, and an experiment's record."""

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from common import ROOT


def give_back(*paths: Path) -> None:
    """Gives the paths, directories with all they hold, to the repository's owner. Does nothing unless run as root."""
    if os.geteuid() != 0:
        return
    owner = ROOT.stat()
    for p in map(Path, paths):
        for q in [p, *(p.rglob("*") if p.is_dir() else [])]:
            os.chown(q, owner.st_uid, owner.st_gid)


def runs_dir(path: Path) -> Path:
    """Makes a directory and the parents it lacks, and gives those it made to the repository's owner. Returns path."""
    path = Path(path)
    made, p = [], path
    while not p.exists():
        made.append(p)
        p = p.parent
    for d in reversed(made):
        try:
            d.mkdir()
        except FileExistsError:  # another process made it meanwhile
            continue
        give_back(d)
    return path


def new_run_dir(parent: Path, pattern: str) -> Path:
    """Makes a new directory under parent, named time.strftime(pattern), and gives it to the repository's owner. If that
    name is taken, waits for the next second's."""
    runs_dir(parent)
    while True:
        d = Path(parent) / time.strftime(pattern)
        try:
            d.mkdir()
        except FileExistsError:
            time.sleep(1.0 - time.time() % 1.0 + 0.01)
            continue
        give_back(d)
        return d


def git_version(repo: Path, dirty: bool = True) -> str | None:
    """The commit of a git tree, as `git describe` says it, with -dirty if there are uncommitted changes. dirty False:
    the commit's 7 hex digits alone. None if git cannot tell."""
    # safe.directory: root in the container does not own the tree.
    args = ["describe", "--always", "--dirty", "--abbrev=7"] if dirty else ["rev-parse", "--short=7", "HEAD"]
    p = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *args], capture_output=True, text=True)
    return p.stdout.strip() or None


class ExperimentRecord:
    """What an experiment keeps as it goes: its directory (out), the lines that it printed (lines), the host's noise
    (noise, HostNoise's records) and what goes to summary.json (data). log: the file in out that each line is appended
    to at once."""

    def __init__(self, out: Path, log: str | None = None) -> None:
        self.out = Path(out)
        self.lines: list[str] = []
        self.data: dict[str, Any] = {}
        self.noise: list[dict[str, Any]] = []
        self._log = open(self.out / log, "a") if log else None

    def log(self, s: str = "") -> None:
        print(s, flush=True)
        self.lines.append(s)
        self.keep(s)

    def keep(self, s: str) -> None:
        """Writes a line for a program (common.line) to the log alone, if there is one: it is not printed."""
        if self._log:
            self._log.write(s + "\n")
            self._log.flush()

    def close(self) -> None:
        if self._log:
            self._log.close()
            self._log = None


class ExperimentTest(ExperimentRecord):
    """The record of an emulator check or of a baseline, in runs/<base>/<name>-<time>/."""

    def __init__(self, name: str, base: str, quick: bool = False) -> None:
        super().__init__(new_run_dir(ROOT / "runs" / base, name.replace("%", "%%") + "-%Y%m%d-%H%M%S"))
        self.name, self.quick = name, quick
        self.cpus: str | None = None  # those of a check's nodes, if not its own (--cpus)
        self.git = git_version(ROOT)

    def dur(self, normal: float, quick: float) -> float:
        return quick if self.quick else normal

    def save(self) -> None:
        (self.out / "summary.txt").write_text("\n".join(self.lines) + "\n")
        (self.out / "summary.json").write_text(json.dumps({"git": self.git, **self.data}, indent=1))
        give_back(self.out)
