"""The experiments on swarm (docs/lab.md): laying the model out (plan), runs on node processes or
emulated nodes (run) from scenarios (scenario: configs/scenarios/) and the survival checks on the
nodes' logs (invariants), the model against llama.cpp (check), where the time goes (analyze), the regression
runs (suite), the llama.cpp RPC baseline (baseline_llama), the performance model (speed_model), the
odds of surviving (survival_odds) and the figures in docs/figures/ (figures)."""
from pathlib import Path

from sim import ROOT

BUILD = ROOT / "build"                          # the C++ (CMakeLists.txt at the root)
LLAMA = ROOT / "third_party" / "llama.cpp"      # its own checkout at the commit swarm follows (dd3417b)
MODEL_FILE = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
MODELS_RAM = Path("/models-ram")    # the model's files on a RAM disk in the container (README, Setup): a node's
                                    # load does not wait for the host's shared disk
MODEL = MODELS_RAM / MODEL_FILE if (MODELS_RAM / MODEL_FILE).exists() else ROOT / "models" / MODEL_FILE


def model_tag(model):
    """the model's name without the shard: Qwen4-35B-A3B-Q4_K_M"""
    return Path(model).name.split("-0000")[0]
