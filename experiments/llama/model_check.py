"""The model on one node must match llama.cpp bit for bit (run in the container).

  docker exec oldnet uv run -m experiments.llama.model_check [--model weights/<first file>.gguf] [-t 16]

Builds the C++, makes llama.cpp's reference outputs once per model, llama.cpp commit and prompt
(runs/ref/<model>-<commit>[-p<k>]/, with dump-ref), then runs model-check on them; exits 0 only if every saved
tensor and every greedy token matches. experiments.run takes its prompts from these references. Then the tokens a
run's nodes must give must not change when no graph is kept and each step yields its node's CPU mid-graph (unchanged()).
--split: also split layers in one process, with nothing split besides the heads and experts and with everything that may
be, which round apart from llama.cpp (each layer alone within 1e-2, the median of each kind within 1e-6).
"""

import argparse
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from functools import cache
from pathlib import Path
from typing import Any

from common import ROOT
from common.record import git_version
from experiments import BUILD, LLAMA, MODEL, checkouts, model_tag, no_core

PROG = "experiments.llama.model_check"

PROMPTS = [  # different texts, so that requests in flight have different histories
    "The history of distributed computing begins with",
    "Here is a simple recipe for bread: first, mix",
    "In a small village by the sea, an old fisherman told the children a story about",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
]
# long prompts: llama.cpp's own documents at the checked-out commit (file, characters or all)
LONG_PROMPTS = [("docs/speculative.md", 6000), ("docs/speculative.md", None), ("docs/build.md", None)]
LONG_CTX = 16384  # llama.cpp's KV cache size for them; the references use one thread, as a node does


def run(cmd: Iterable[object], **kw: Any) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(c) for c in cmd], text=True, capture_output=True, preexec_fn=no_core, **kw)


@cache
def llama_commit() -> str:
    """the llama.cpp commit checked out (its references depend on it)"""
    return git_version(LLAMA, dirty=False) or ""


def ref_named(model: str | Path, which: str) -> Path:
    """The directory of llama.cpp's reference outputs for model and the llama.cpp commit checked out, of the prompt
    which: this checkout's, or the main one's if they are made there and not here"""
    at = [c / "runs" / "ref" / f"{model_tag(model)}-{llama_commit()}{which}" for c in checkouts()]
    return next((d for d in at if (d / "tokens.txt").exists()), at[0])


def ref_dir(model: str | Path, k: int = 0) -> Path:
    """... of PROMPTS[k]"""
    return ref_named(model, f"-p{k}" if k else "")


def ref_dir_long(model: str | Path, k: int) -> Path:
    """... of LONG_PROMPTS[k]"""
    return ref_named(model, f"-long{k}")


def long_prompt(k: int) -> str:
    path, chars = LONG_PROMPTS[k]
    text = (LLAMA / path).read_text()
    return text[:chars] if chars else text


def make_long_refs(model: str | Path) -> list[Path]:
    refs = [ref_dir_long(model, k) for k in range(len(LONG_PROMPTS))]
    for k, ref in enumerate(refs):
        if (ref / "tokens.txt").exists():
            continue
        ref.mkdir(parents=True, exist_ok=True)
        (ref / "prompt.txt").write_text(long_prompt(k))
        print(f"making llama.cpp's reference outputs in {ref} (one thread: slow)", flush=True)
        p = run(
            [
                BUILD / "dump-ref",
                "-m",
                model,
                "-o",
                ref,
                "-f",
                ref / "prompt.txt",
                "-c",
                LONG_CTX,
                "-t",
                1,
                "--from-step",
                1,
            ]
        )
        if p.returncode:
            sys.exit(f"{PROG}: dump-ref failed\n{p.stderr[-3000:]}")
        print("  " + p.stderr.strip().splitlines()[-1], flush=True)
    return refs


def unchanged(model: str | Path, ref: Path) -> tuple[bool, str]:
    """(ok, detail): the tokens a run's nodes must give (model-check --gen; two nodes a layer, a thread each, the PLE
    layer's products split) against the same with no graph kept and a node's CPU yielded mid-graph every 64 ops"""
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        (d / "prompt.txt").write_text((ref / "tokens.txt").read_text().splitlines()[0].split(maxsplit=1)[1] + "\n")
        base = [
            BUILD / "model-check",
            "--model",
            model,
            "--split",
            2,
            "--splits",
            "ple",
            "-t",
            2,
            "--prompt",
            d / "prompt.txt",
            "--n-gen",
            16,
        ]
        for out, extra in (("plain", []), ("varied", ["--graph-cap", 0, "--yield", 64])):
            p = run(base + ["--gen", d / out, *extra])
            if p.returncode:
                return False, (p.stdout + p.stderr)[-2000:]
        # each file: the prompt's line, then a generated token a line
        plain, varied = ((d / x).read_text().splitlines()[1:] for x in ("plain", "varied"))
    gave = next((line for line in p.stdout.splitlines() if "let go mid-graph" in line), "")
    return plain == varied, (
        f"{len(plain)} generated tokens; {gave}" if plain == varied else f"{plain} against {varied}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n")[0])
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("-t", type=int, default=16, help="threads")
    ap.add_argument(
        "--long", action="store_true", help="also the long prompts (contexts over 2048), with one thread: slow"
    )
    ap.add_argument("--refs-only", action="store_true", help="make the references and stop")
    ap.add_argument("--split", action="store_true", help="also split layers, in one process")
    a = ap.parse_args()

    for cmd in (["cmake", "-S", ROOT, "-B", BUILD], ["cmake", "--build", BUILD, "-j", a.t]):
        p = run(cmd)
        if p.returncode:
            sys.exit(f"{PROG}: build failed\n{p.stdout[-3000:]}{p.stderr[-3000:]}")

    refs = [ref_dir(a.model, k) for k in range(len(PROMPTS))]
    for ref, prompt in zip(refs, PROMPTS, strict=True):
        if not (ref / "tokens.txt").exists():
            print(f"making llama.cpp's reference outputs in {ref}", flush=True)
            p = run([BUILD / "dump-ref", "-m", a.model, "-o", ref, "-p", prompt, "-t", a.t])
            if p.returncode:
                sys.exit(f"{PROG}: dump-ref failed\n{p.stderr[-3000:]}")

    long_refs = make_long_refs(a.model) if a.long else []
    if a.refs_only:
        return

    ok = True
    ref = refs[0]
    checks = [("the reference prompt", ["--ref", ref]), ("each layer alone", ["--layerwise", ref])]
    checks += [(f"prompt {k}", ["--ref", refs[k]]) for k in range(1, len(refs))]
    checks += [(f"long prompt {k}, one thread", ["--ref", r, "-t", 1]) for k, r in enumerate(long_refs)]
    if a.split:
        checks += [("split over 1 node", ["--ref", ref, "--split", 1])]
        for sp in ("none", "mixes,ple"):  # what is split besides the heads and experts
            checks += [
                (f"each layer alone, split {P}, {sp}", ["--layerwise", ref, "--split", P, "--splits", sp])
                for P in (2, 4, 8)
            ]
            checks += [(f"split over 8 nodes, {sp}", ["--ref", ref, "--split", 8, "--splits", sp])]
    for name, extra in checks:
        p = run([BUILD / "model-check", *extra, "--model", a.model] + ([] if "-t" in extra else ["-t", a.t]))
        lines = p.stdout.strip().splitlines()
        verdict = lines[-1] if lines else "no output"
        detail = next((line for line in lines if line.startswith("greedy") or "layer by layer" in line), "")
        print(f"{name:30} {verdict:18} {detail}", flush=True)
        if p.returncode:
            ok = False
            print(p.stdout[-4000:] + p.stderr[-2000:])
    same, detail = unchanged(a.model, ref)
    print(f"{'no graphs, yielding':30} {'PASS: same tokens' if same else 'FAIL':18} {detail}", flush=True)
    ok = ok and same
    print(
        ("all checks pass: bit for bit with llama.cpp" + (" (split layers: see above)" if a.split else ""))
        if ok
        else "check FAILED"
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
