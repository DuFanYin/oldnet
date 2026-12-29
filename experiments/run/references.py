"""What a run is held to: the prompts' tokens, and the tokens the same split gives in one process (model-check
--gen)."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from common.record import give_back, runs_dir
from experiments import model_tag
from experiments.llama.model_check import ref_dir, ref_dir_long
from experiments.run import RUN_REF
from experiments.run.host import child_setup
from experiments.run.options import Options, refusal


def prompt_tokens(said: str, model: Path) -> list[int]:
    """the token ids of a --prompt (see the package's doc)"""
    if said.startswith("p") and said[1:].isdigit():
        return prompt_of(ref_dir(model, int(said[1:])))
    if said.startswith("long"):
        name, _, m = said.partition(":")
        tokens = prompt_of(ref_dir_long(model, int(name[4:] or 0)))
        return tokens[: int(m)] if m else tokens
    return [int(x) for x in Path(said).read_text().split()]


def prompt_of(reference: Path) -> list[int]:
    """the prompt of one of llama.cpp's reference outputs: its tokens.txt's first line, after a word"""
    return [int(x) for x in (reference / "tokens.txt").read_text().splitlines()[0].split()[1:]]


def references(o: Options, prompts: list[list[int]], splits: str) -> list[list[int]]:
    """The tokens each prompt must give, made once: a file's name has all that they follow from, the model, the shards
    of a stage, what of a layer is split (splits, RunBudget's), the chunks, how many tokens, a node's threads, the
    prompt and the model-check binary (a split layer's arithmetic is the binary's, and one made by another is not this
    one's)"""
    runs_dir(RUN_REF)
    binary = hashlib.sha1((o.bin / "model-check").read_bytes()).hexdigest()[:10]
    paths = [
        RUN_REF
        / (
            f"{model_tag(o.model)}-P{o.P}-C{o.chunk_len}-n{o.n_gen}-t{o.threads}-"
            f"{hashlib.sha1(' '.join(map(str, p)).encode()).hexdigest()[:12]}-s{splits}-m{binary}.txt"
        )
        for p in prompts
    ]
    missing = [(p, path) for p, path in zip(prompts, paths, strict=True) if not path.exists()]
    if missing:
        make_references(o, missing, splits)
    return [[int(x) for x in path.read_text().splitlines()[1:]] for path in paths]


def make_references(o: Options, missing: list[tuple[list[int], Path]], splits: str) -> None:
    """each prompt's, to its path, all in one process"""
    tmp = RUN_REF / f"tmp-{os.getpid()}"
    tmp.mkdir(exist_ok=True)
    try:
        cmd = [
            o.bin / "model-check",
            "--gen",
            tmp / "gen",
            "--model",
            o.model,
            "--split",
            o.P,
            "--splits",
            splits,
            "--chunk-len",
            o.chunk_len,
            "--n-gen",
            o.n_gen,
            "-t",
            o.threads * o.P,
        ]  # each rank a node's threads
        for i, (p, _) in enumerate(missing):
            (tmp / f"prompt{i}.txt").write_text(" ".join(map(str, p)) + "\n")
            cmd += ["--prompt", tmp / f"prompt{i}.txt"]
        print(f"making {len(missing)} reference(s) in one process: {' '.join(map(str, cmd))}", flush=True)
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, preexec_fn=child_setup)
        if r.returncode:
            raise refusal(f"the reference failed\n{(r.stdout + r.stderr)[-3000:]}")
        for i, (_, path) in enumerate(missing):
            shutil.move(tmp / ("gen" if len(missing) == 1 else f"gen.{i}"), path)
            give_back(path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
