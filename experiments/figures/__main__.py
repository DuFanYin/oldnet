import argparse
import sys

import experiments.figures as package
from experiments.figures import diagrams, emulator_checks, llama_rpc, survival
from experiments.figures.style import OUT

FIGURES = {  # by the file each writes
    "arch": diagrams.fig_architecture,
    "hardware": diagrams.fig_hardware,
    "wan": diagrams.fig_wan,
    "cpu_share": emulator_checks.fig_cpu,
    "scheduling": emulator_checks.fig_scheduling,
    "memory_bandwidth": emulator_checks.fig_bandwidth,
    "memory_l3": emulator_checks.fig_cache,
    "network_latency": emulator_checks.fig_network,
    "dilation": emulator_checks.fig_dilation,
    "llama_rpc": llama_rpc.fig_llama_rpc,
    "survival_odds": survival.fig_survival_odds,
}


def main() -> None:
    ap = argparse.ArgumentParser(prog="experiments.figures", description=package.__doc__.split("\n")[0])
    ap.add_argument("names", nargs="*", metavar="NAME", help=f"of {', '.join(FIGURES)} (default: all)")
    names = ap.parse_args().names or list(FIGURES)
    unknown = [n for n in names if n not in FIGURES]
    if unknown:
        sys.exit(f"experiments.figures: no figure {', '.join(unknown)}: {', '.join(FIGURES)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        FIGURES[name]()


if __name__ == "__main__":
    main()
