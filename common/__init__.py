"""What the repository's programs in Python share, the emulator and the experiments alike: where its files are (here),
what they leave under runs/ (record), the signals that end them (signals), the devices' numbers (device), and the lines
a process writes for programs (line; line.h is the C++ that writes them)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"          # what CMake builds: the C++, and the emulator's programs in C


def built(exe, src):
    """exe, a program CMake builds from src; ends the process if it is missing or older than src."""
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        sys.exit(f"{exe} is missing or older than {src}: build it with cmake --build build (README.md)")
    return exe
