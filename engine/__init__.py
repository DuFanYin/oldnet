"""swarm's engine: the nodes and client in C++ (src/), and running, checking and analysing them: plan
(layouts and plan files), run (a run on local processes or emulated nodes), check (against
llama.cpp), analyze (where the time goes)."""
from pathlib import Path

from sim import ROOT

BUILD = ROOT / "engine" / "build"
LLAMA = ROOT / "third_party" / "llama.cpp"      # its own checkout at the commit the engine follows (dd3417b)
MODEL = ROOT / "models" / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"


def model_tag(model):
    """the model's name without the shard: Qwen4-35B-A3B-Q4_K_M"""
    return Path(model).name.split("-0000")[0]
