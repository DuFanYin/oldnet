"""What experiments leave under runs/: directories made and left to the repository's owner (the container runs as
root), the code's version, and an experiment's record (ExperimentRecord: its directory, the lines it printed, the host's
noise, what goes to summary.json; ExperimentTest: an emulator check's or a baseline's, under runs/<base>/)."""
import json
import os
import subprocess
import time
from pathlib import Path

from emulator import ROOT


def give_back(*paths):
    """Run as root, leave paths (directories with all they hold) to the repository's owner, so that
    the host user can change and remove them; nothing otherwise."""
    if os.geteuid() != 0:
        return
    owner = ROOT.stat()
    for p in map(Path, paths):
        for q in [p, *(p.rglob("*") if p.is_dir() else [])]:
            os.chown(q, owner.st_uid, owner.st_gid)


def runs_dir(path):
    """path, a directory, made with whatever parents it lacks; run as root, every directory made here is left to
    the repository's owner (not those that were there before). Returns path."""
    path = Path(path)
    made, p = [], path
    while not p.exists():
        made.append(p)
        p = p.parent
    for d in reversed(made):
        try:
            d.mkdir()
        except FileExistsError:         # another process made it meanwhile
            continue
        give_back(d)
    return path


def new_run_dir(parent, pattern):
    """A new directory under parent (made with runs_dir), named time.strftime(pattern) for now; when that name is
    taken (a run started in the same second as another), the next second's. Left to the repository's owner."""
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


def git_version(repo, dirty=True):
    """The commit of a git tree: `git describe` (a tag if there is one, the commit's 7 hex digits, -dirty if it has
    uncommitted changes), or with dirty False the commit's 7 hex digits alone; None if git cannot tell. Run as root
    on a tree owned by the host user, hence safe.directory."""
    args = ["describe", "--always", "--dirty", "--abbrev=7"] if dirty else ["rev-parse", "--short=7", "HEAD"]
    p = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *args], capture_output=True, text=True)
    return p.stdout.strip() or None


class ExperimentRecord:
    """What an experiment keeps as it goes: its directory (out), the lines it printed (lines; with log, each also
    appended to out/<log> at once, and so is a line a program reads, which is not printed: keep()), the host's noise
    (noise: HostNoise's records) and what goes to summary.json (data). What up() and HostNoise use of an
    experiment."""

    def __init__(self, out, log=None):
        self.out = Path(out)
        self.lines, self.data, self.noise = [], {}, []
        self._log = open(self.out / log, "a") if log else None

    def log(self, s=""):
        print(s, flush=True)
        self.lines.append(s)
        if self._log:
            self._log.write(s + "\n")
            self._log.flush()

    def keep(self, s):
        """a line for a program (experiments.line), to out/<log> alone: not printed, not among lines"""
        self._log.write(s + "\n")
        self._log.flush()

    def close(self):
        if self._log:
            self._log.close()
            self._log = None


class ExperimentTest(ExperimentRecord):
    """an emulator check or a baseline: runs/<base>/<name>-<time>/, its summary.txt the lines it printed"""

    def __init__(self, name, base, quick=False):
        super().__init__(new_run_dir(ROOT / "runs" / base, name.replace("%", "%%") + "-%Y%m%d-%H%M%S"))
        self.name, self.quick = name, quick
        self.cpus = None                    # a check's nodes on other CPUs than its own (--cpus)
        self.git = git_version(ROOT)        # the code this run used, recorded in summary.json

    def dur(self, normal, quick):
        return quick if self.quick else normal

    def save(self):
        (self.out / "summary.txt").write_text("\n".join(self.lines) + "\n")
        (self.out / "summary.json").write_text(json.dumps({"git": self.git, **self.data}, indent=1))
        give_back(self.out)
