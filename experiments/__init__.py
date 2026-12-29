"""The experiments: the system run, and checked against what it must do. run: a run of real node processes;
playback: a run's timeline, and the page that plays it; llama: the model against llama.cpp, and llama.cpp's own RPC
backend as a baseline; bench/ (C++): a shard's steps timed as the device's; figures: the programs that draw the
figures, into docs/figures/, which they make. Here: where the files are, and which model they use."""

import resource
from pathlib import Path

from common import BUILD as BUILD  # (its programs take it from here)
from common import ROOT, main_checkout

LLAMA = ROOT / "third_party" / "llama.cpp"  # its own checkout at the commit followed (dd3417b)
MODEL_FILE = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
MODELS_RAM = Path("/models-ram")  # the model's files on a RAM disk in the container (README, Setup): a node's
# load does not wait for the host's shared disk
MODEL = MODELS_RAM / MODEL_FILE if (MODELS_RAM / MODEL_FILE).exists() else ROOT / "weights" / MODEL_FILE


def checkouts() -> list[Path]:
    """This checkout of the repository and, of a worktree, the main one too: what is made once, whatever our code
    (llama.cpp's reference outputs, runs/ref), is in either"""
    return list(dict.fromkeys([ROOT, main_checkout(ROOT)]))


def model_tag(model: str | Path) -> str:
    """the model's name without the file's number: Qwen4-35B-A3B-Q4_K_M"""
    return Path(model).name.split("-0000")[0]


def no_core() -> None:
    """in a process about to exec a program of ours: no core file (a crash must not leave a 20 GB one)"""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
