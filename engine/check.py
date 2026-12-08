"""Regression check: the engine must match llama.cpp bit for bit (run in the swarm container).

  docker exec swarm uv run -m engine.check [--model models/<first shard>.gguf] [-t 16]

Builds the engine, makes llama.cpp's reference outputs once per model, llama.cpp commit and
prompt (runs/ref/<model>-<commit>[-p<k>]/, with engine/build/dump-ref), then runs the first prompt
with the weights mapped, with the weights loaded as a node does, and every layer alone, and the
other prompts with the weights mapped. Exits 0 only if every saved tensor and every greedy token
matches. engine.run --check gives the requests these prompts in turn.

--split: also split layers (the design notes) in one process: with 1 node per layer
bit for bit; every layer alone split over 2, 4 and 8 nodes, rounding apart from llama.cpp (the
median layer of each kind within 1e-6, every layer within 1e-2; a wrong share of a tensor moves
every layer of its kind by 1e-2 and more); the first prompt split over 8 nodes, whose nodes must
agree (its tokens follow llama.cpp's up to rounding, reported).
"""
import argparse
import resource
import subprocess
import sys
from functools import cache
from pathlib import Path

from engine import BUILD, LLAMA, MODEL, ROOT, model_tag
from sim import give_back

PROMPTS = [     # different texts, so that requests in flight have different histories
    "The history of distributed computing begins with",
    "Here is a simple recipe for bread: first, mix",
    "In a small village by the sea, an old fisherman told the children a story about",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
]
# long prompts: llama.cpp's own documents at the checked-out commit (file, characters or all)
LONG_PROMPTS = [("docs/speculative.md", 6000), ("docs/speculative.md", None), ("docs/build.md", None)]
LONG_CTX = 16384        # llama.cpp's KV cache size for them; the references use one thread, as a node does


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))    # a crash must not leave a 20 GB core file


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], text=True, capture_output=True, preexec_fn=no_core, **kw)


@cache
def llama_commit():
    """the llama.cpp commit checked out (its references depend on it)"""
    return run(["git", "-c", "safe.directory=*", "-C", LLAMA, "rev-parse", "--short=7", "HEAD"]).stdout.strip()


def ref_dir(model, k=0):
    """Where llama.cpp's reference outputs for model and PROMPTS[k] are, for the llama.cpp commit
    checked out."""
    return ROOT / "runs" / "ref" / (f"{model_tag(model)}-{llama_commit()}" + (f"-p{k}" if k else ""))


def ref_dir_long(model, k):
    base = ref_dir(model)
    return base.with_name(f"{base.name}-long{k}")


def long_prompt(k):
    path, chars = LONG_PROMPTS[k]
    text = (LLAMA / path).read_text()
    return text[:chars] if chars else text


def make_long_refs(model):
    refs = [ref_dir_long(model, k) for k in range(len(LONG_PROMPTS))]
    for k, ref in enumerate(refs):
        if (ref / "tokens.txt").exists():
            continue
        ref.mkdir(parents=True, exist_ok=True)
        (ref / "prompt.txt").write_text(long_prompt(k))
        print(f"making llama.cpp's reference outputs in {ref} (one thread: slow)", flush=True)
        p = run([BUILD / "dump-ref", "-m", model, "-o", ref, "-f", ref / "prompt.txt", "-c", LONG_CTX, "-t", 1,
                 "--from-step", 1])
        if p.returncode:
            sys.exit(f"engine.check: dump-ref failed\n{p.stderr[-3000:]}")
        print("  " + p.stderr.strip().splitlines()[-1], flush=True)
    return refs


def ref_tokens(ref):
    """(prompt, greedy tokens) from dump-ref's tokens.txt: "prompt id id ...", then one line per token."""
    lines = (Path(ref) / "tokens.txt").read_text().splitlines()
    return [int(x) for x in lines[0].split()[1:]], [int(line.split()[0]) for line in lines[1:] if line.strip()]


def split_ref(ref, model, P):
    """(prompt, greedy tokens) of llama.cpp's prompt in ref with every layer split over P nodes in one
    process, a thread each as a node: what split nodes must give, bit for bit (made once, as
    <ref>/split<P>.txt; an engine change that adds the parts in another order must delete it)"""
    path = Path(ref) / f"split{P}.txt"
    if not path.exists():
        print(f"making the {P}-way split's tokens in one process: {path}", flush=True)
        p = run([BUILD / "swarm-node", "--ref", ref, "--model", model, "--split", P, "-t", P, "--gen-out", path])
        if p.returncode or not path.exists():
            sys.exit(f"engine.check: the split in one process failed\n{(p.stdout + p.stderr)[-3000:]}")
        give_back(path)             # engine.run makes it as root with emulated nodes
    lines = path.read_text().splitlines()
    return [int(x) for x in lines[0].split()[1:]], [int(x) for x in lines[1:]]


def main():
    ap = argparse.ArgumentParser(prog="engine.check", description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("-t", type=int, default=16, help="threads")
    ap.add_argument("--long", action="store_true",
                    help="also the long prompts (contexts over 2048), with one thread: slow")
    ap.add_argument("--refs-only", action="store_true", help="make the references and stop")
    ap.add_argument("--split", action="store_true", help="also split layers, in one process")
    a = ap.parse_args()

    for cmd in (["cmake", "-S", ROOT / "engine", "-B", BUILD], ["cmake", "--build", BUILD, "-j", a.t]):
        p = run(cmd)
        if p.returncode:
            sys.exit(f"engine.check: build failed\n{p.stdout[-3000:]}{p.stderr[-3000:]}")

    refs = [ref_dir(a.model, k) for k in range(len(PROMPTS))]
    for ref, prompt in zip(refs, PROMPTS, strict=True):
        if not (ref / "tokens.txt").exists():
            print(f"making llama.cpp's reference outputs in {ref}", flush=True)
            p = run([BUILD / "dump-ref", "-m", a.model, "-o", ref, "-p", prompt, "-t", a.t])
            if p.returncode:
                sys.exit(f"engine.check: dump-ref failed\n{p.stderr[-3000:]}")

    long_refs = make_long_refs(a.model) if a.long else []
    if a.refs_only:
        return

    ok = True
    ref = refs[0]
    checks = [("weights mapped", ["--ref", ref]), ("weights as a node loads them", ["--ref", ref, "--private"]),
              ("each layer alone", ["--layerwise", ref])]
    checks += [(f"prompt {k}, weights mapped", ["--ref", refs[k]]) for k in range(1, len(refs))]
    checks += [(f"long prompt {k}, one thread", ["--ref", r, "-t", 1]) for k, r in enumerate(long_refs)]
    if a.split:
        checks += [("split over 1 node", ["--ref", ref, "--split", 1])]
        checks += [(f"each layer alone, split {P}", ["--layerwise", ref, "--split", P]) for P in (2, 4, 8)]
        checks += [("split over 8 nodes", ["--ref", ref, "--split", 8])]
    for name, extra in checks:
        p = run([BUILD / "swarm-node", *extra, "--model", a.model] + ([] if "-t" in extra else ["-t", a.t]))
        lines = p.stdout.strip().splitlines()
        verdict = lines[-1] if lines else "no output"
        detail = next((line for line in lines if line.startswith("greedy") or "layer by layer" in line), "")
        print(f"{name:30} {verdict:18} {detail}", flush=True)
        if p.returncode:
            ok = False
            print(p.stdout[-4000:] + p.stderr[-2000:])
    print(("all checks pass: bit for bit with llama.cpp" + (" (split layers: see above)" if a.split else ""))
          if ok else "check FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
