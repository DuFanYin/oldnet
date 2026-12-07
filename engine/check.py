#!/usr/bin/env python3
"""Regression check: the engine must match llama.cpp bit for bit (run in the swarm container).

  docker exec swarm uv run engine/check.py [--model models/<first shard>.gguf] [-t 16]

Builds the engine, makes llama.cpp's reference outputs once per model, llama.cpp commit and
prompt (runs/ref/<model>-<commit>[-p<k>]/, with engine/build/dump-ref), then runs the first prompt
with the weights mapped, with the weights loaded as a node does, and every layer alone, and the
other prompts with the weights mapped. Exits 0 only if every saved tensor and every greedy token
matches. engine/run.py --check gives the requests these prompts in turn.
"""
import argparse
import resource
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "engine" / "build"
MODEL = ROOT / "models" / "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
PROMPTS = [	# different texts, so that requests in flight have different histories
    "The history of distributed computing begins with",
    "Here is a simple recipe for bread: first, mix",
    "In a small village by the sea, an old fisherman told the children a story about",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
]


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))	# a crash must not leave a 20 GB core file


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], text=True, capture_output=True, preexec_fn=no_core, **kw)


def ref_dir(model, k=0):
    """Where llama.cpp's reference outputs for model and PROMPTS[k] are, for the llama.cpp commit
    checked out."""
    llama = run(["git", "-c", "safe.directory=*", "-C", ROOT / "third_party" / "llama.cpp", "rev-parse", "--short=7",
                 "HEAD"]).stdout.strip()
    return ROOT / "runs" / "ref" / (f"{Path(model).name.split('-0000')[0]}-{llama}" + (f"-p{k}" if k else ""))


def ref_tokens(ref):
    """(prompt, greedy tokens) from dump-ref's tokens.txt: "prompt id id ...", then one line per token."""
    lines = (Path(ref) / "tokens.txt").read_text().splitlines()
    return [int(x) for x in lines[0].split()[1:]], [int(l.split()[0]) for l in lines[1:] if l.strip()]


def main():
    ap = argparse.ArgumentParser(prog="check", description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("-t", type=int, default=16, help="threads")
    a = ap.parse_args()

    for cmd in (["cmake", "-S", ROOT / "engine", "-B", BUILD], ["cmake", "--build", BUILD, "-j", a.t]):
        p = run(cmd)
        if p.returncode:
            sys.exit(f"check: build failed\n{p.stdout[-3000:]}{p.stderr[-3000:]}")

    refs = [ref_dir(a.model, k) for k in range(len(PROMPTS))]
    for ref, prompt in zip(refs, PROMPTS):
        if not (ref / "tokens.txt").exists():
            print(f"making llama.cpp's reference outputs in {ref}", flush=True)
            p = run([BUILD / "dump-ref", "-m", a.model, "-o", ref, "-p", prompt, "-t", a.t])
            if p.returncode:
                sys.exit(f"check: dump-ref failed\n{p.stderr[-3000:]}")

    ok = True
    ref = refs[0]
    checks = [("weights mapped", ["--ref", ref]), ("weights as a node loads them", ["--ref", ref, "--private"]),
              ("each layer alone", ["--layerwise", ref])]
    checks += [(f"prompt {k}, weights mapped", ["--ref", refs[k]]) for k in range(1, len(refs))]
    for name, extra in checks:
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
