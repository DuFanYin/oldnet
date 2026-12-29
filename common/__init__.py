"""What the repository's programs in Python share: where its files are (here), what they leave under runs/ (record), the
signals that end them (signals), the devices' numbers (device), what a plan's budget says (budget), the lines a process
writes for programs (line), and lists of CPUs or nodes written as ranges (ranges)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"  # what CMake builds


def main_checkout(root: Path = ROOT) -> Path:
    """The checkout that root is a worktree of, or root."""
    git = root / ".git"
    if not git.is_file():
        return root
    ours = root / git.read_text().partition("gitdir:")[2].strip()  # <the main one>/.git/worktrees/<name>
    return ours.resolve().parents[2]


def built(exe: Path, src: Path) -> Path:
    """Returns exe, a program that CMake builds from src. Ends the process if it is missing or older than src."""
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        sys.exit(f"{exe} is missing or older than {src}: build it with cmake --build build (README.md)")
    return exe
