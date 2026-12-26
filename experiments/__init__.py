"""The experiments (docs/experiments.md): the system run, and checked against what it must do. run: a run of real
node processes; llama: the model against llama.cpp, and llama.cpp's own RPC backend as a baseline; predict/ (C++):
what follows from a layout without running it; bench/ (C++): a shard's steps timed as the device's; figures: the
figures in docs/figures/. Here: where the files are, and which model they use."""
import resource
from pathlib import Path

from emulator import BUILD as BUILD  # what CMakeLists.txt builds: the C++ and the emulator's C programs
from emulator import ROOT

LLAMA = ROOT / "third_party" / "llama.cpp"      # its own checkout at the commit followed (dd3417b)
MODEL_FILE = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
MODELS_RAM = Path("/models-ram")    # the model's files on a RAM disk in the container (README, Setup): a node's
                                    # load does not wait for the host's shared disk
MODEL = MODELS_RAM / MODEL_FILE if (MODELS_RAM / MODEL_FILE).exists() else ROOT / "models" / MODEL_FILE


def checkouts():
    """This checkout of the repository and, of a worktree, the main one too: what is made once, whatever our code
    (llama.cpp's reference outputs, runs/ref), is in either"""
    at = ROOT / ".git"
    if not at.is_file():
        return [ROOT]
    ours = ROOT / at.read_text().partition("gitdir:")[2].strip()    # <the main one>/.git/worktrees/<name>
    return [ROOT, ours.resolve().parents[2]]


def model_tag(model):
    """the model's name without the file's number: Qwen4-35B-A3B-Q4_K_M"""
    return Path(model).name.split("-0000")[0]


def no_core():
    """in a process about to exec a program of ours: no core file (a crash must not leave a 20 GB one)"""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
