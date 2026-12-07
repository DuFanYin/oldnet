#!/usr/bin/env python3
"""Regression check: the engine must match llama.cpp bit for bit (run in the swarm container).

  docker exec swarm uv run engine/check.py [--model models/<first shard>.gguf] [-t 16]

Builds the engine, makes llama.cpp's reference outputs once per model and llama.cpp commit
(runs/ref/<model>-<commit>/, with engine/build/dump-ref), then runs the reference prompt with
the weights mapped and with the weights loaded as a node does, and every layer alone. Exits 0
only if every saved tensor and every greedy token matches.
"""
import argparse
import resource
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "engine" / "build"
MODEL = ROOT / "models" / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))	# a crash must not leave a 20 GB core file


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], text=True, capture_output=True, preexec_fn=no_core, **kw)


def main():
    ap = argparse.ArgumentParser(prog="check", description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("-t", type=int, default=16, help="threads")
    a = ap.parse_args()

    for cmd in (["cmake", "-S", ROOT / "engine", "-B", BUILD], ["cmake", "--build", BUILD, "-j", a.t]):
        p = run(cmd)
        if p.returncode:
            sys.exit(f"check: build failed\n{p.stdout[-3000:]}{p.stderr[-3000:]}")

    llama = run(["git", "-C", ROOT / "third_party" / "llama.cpp", "rev-parse", "--short=7", "HEAD"]).stdout.strip()
    ref = ROOT / "runs" / "ref" / f"{a.model.name.split('-0000')[0]}-{llama}"
    if not (ref / "tokens.txt").exists():
        print(f"making llama.cpp's reference outputs in {ref}", flush=True)
        p = run([BUILD / "dump-ref", "-m", a.model, "-o", ref, "-t", a.t])
        if p.returncode:
            sys.exit(f"check: dump-ref failed\n{p.stderr[-3000:]}")

    ok = True
    for name, extra in (("weights mapped", ["--ref", ref]), ("weights as a node loads them", ["--ref", ref, "--private"]),
                        ("each layer alone", ["--layerwise", ref])):
        p = run([BUILD / "swarm-node", *extra, "--model", a.model, "-t", a.t])
        lines = p.stdout.strip().splitlines()
        verdict = lines[-1] if lines else "no output"
        detail = next((l for l in lines if l.startswith(("greedy", "layer by layer"))), "")
        print(f"{name:30} {verdict:18} {detail}", flush=True)
        if p.returncode:
            ok = False
            print(p.stdout[-4000:] + p.stderr[-2000:])
    print("all checks pass: bit for bit with llama.cpp" if ok else "check FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
