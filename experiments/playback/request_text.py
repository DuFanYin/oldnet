"""A request's text for a timeline (timeline.md, `prompt`): the prompt and the answer of a reference run of the real
model, its tokens turned back into text with the model's own vocabulary.

  uv run -m experiments.playback.request_text runs/ref/<run>/tokens.txt weights/<model>.gguf > request_text.json

tokens.txt is dump-ref's (experiments/llama/dump_ref.cpp): the prompt's tokens on its first line, then the token
decoded at each step, first on its line. The vocabulary is read from the model file's metadata (the first file of a
model in several); nothing else of the model is read. What is written: the prompt's text (of a prompt in the model's
chat format, what the user's turn says) and how many tokens it is, and the answer a piece a token.
experiments.playback.timeline --said gives it to a run of a prompt as long: the simulator's model has a token's cost
and not its text, and which tokens come is the same with or without faults."""

import argparse
import json
import re
import struct
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

# GGUF's types of a metadata value: the numbers' as struct writes them, a string, an array
NUMBERS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
UINT32, STRING, ARRAY, UINT64 = 4, 8, 9, 10


def vocabulary(path: str | Path) -> list[str]:
    """The model's tokens as its file gives them (tokenizer.ggml.tokens of a GGUF file's metadata)."""
    with open(path, "rb") as f:

        def number(kind: int) -> int:
            form = "<" + NUMBERS[kind]
            return struct.unpack(form, f.read(struct.calcsize(form)))[0]

        def string() -> str:
            return f.read(number(UINT64)).decode("utf-8", "replace")

        def value(kind: int) -> Any:
            if kind == STRING:
                return string()
            if kind == ARRAY:
                item_kind, count = number(UINT32), number(UINT64)
                return [value(item_kind) for _ in range(count)]
            return number(kind)

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        number(UINT32)  # the format's version
        number(UINT64)  # how many tensors
        for _ in range(number(UINT64)):
            key = string()
            read = value(number(UINT32))
            if key == "tokenizer.ggml.tokens":
                return read
    raise ValueError(f"{path}: no vocabulary in its metadata")


def byte_of() -> dict[str, int]:
    """The byte each character of a token stands for (the byte-level BPE's table, GPT-2's: the printable bytes are
    themselves, the others the characters from 256 on)."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [byte for byte in range(256) if byte not in printable]
    return {chr(byte): byte for byte in printable} | {chr(256 + i): byte for i, byte in enumerate(others)}


def pieces(tokens: Iterable[int], vocab: Sequence[str]) -> list[str]:
    """The text of each token; a token that is not whole characters by itself is joined to the next ones."""
    table, out, held = byte_of(), [], b""
    for token in tokens:
        word = vocab[token]
        held += bytes(table[ch] for ch in word) if all(ch in table for ch in word) else word.encode()
        try:
            out.append(held.decode("utf-8"))
            held = b""
        except UnicodeDecodeError:
            out.append("")
    return out


def asked(text: str) -> str:
    """What a prompt asks: of one in the model's chat format, what its last user's turn says, without the format's
    marks around it; any other prompt as it is."""
    turns = re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", text, flags=re.DOTALL)
    return turns[-1].strip() if turns else text


def text_of(prompt: Sequence[int], answer: Sequence[int], model: str | Path) -> dict[str, Any]:
    """a timeline's `prompt` of a request's tokens and its answer's, by the vocabulary of the model's file"""
    vocab = vocabulary(model)
    return {"tokens": len(prompt), "text": asked("".join(pieces(prompt, vocab))), "answer": pieces(answer, vocab)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tokens", help="a reference run's tokens.txt")
    parser.add_argument("model", help="the model's GGUF file that holds its metadata")
    args = parser.parse_args()
    with open(args.tokens) as f:
        first = f.readline().split()
        if first[:1] != ["prompt"]:
            raise SystemExit(f"{args.tokens}: its first line is not the prompt's tokens")
        prompt = [int(x) for x in first[1:]]
        answer = [int(line.split()[0]) for line in f if line.strip()]
    json.dump(text_of(prompt, answer, args.model), sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
