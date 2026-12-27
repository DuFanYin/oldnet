"""A request's text for a timeline (timeline.md, `prompt`): the prompt and the answer of a reference run of the real
model, its tokens turned back into text with the model's own vocabulary.

  uv run -m experiments.playback.said runs/ref/<run>/tokens.txt weights/<model>.gguf > said.json

tokens.txt is dump-ref's (experiments/llama/dump_ref.cpp): the prompt's tokens on its first line, then the token
decoded at each step, first on its line. The vocabulary is read from the model file's metadata (the first file of a
model in several); nothing else of the model is read. What is written: the prompt's text and how many tokens it is,
and the answer a piece a token. experiments.playback.timeline --said gives it to a run of a prompt as long: the
simulator's model has a token's cost and not its text, and which tokens come is the same with or without faults."""
import argparse
import json
import struct
import sys

STRING, ARRAY = 8, 9
SIZES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def vocabulary(path):
    """The model's tokens as its file gives them (tokenizer.ggml.tokens of a GGUF file's metadata)."""
    with open(path, "rb") as f:
        def number(kind):
            fmt = "<" + SIZES[kind]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def string():
            return f.read(number(10)).decode("utf-8", "replace")

        def value(kind):
            if kind == STRING:
                return string()
            if kind == ARRAY:
                of, n = number(4), number(10)
                return [value(of) for _ in range(n)]
            return number(kind)

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        number(4)                                   # the format's version
        number(10)                                  # tensors
        for _ in range(number(10)):
            key = string()
            v = value(number(4))
            if key == "tokenizer.ggml.tokens":
                return v
    raise ValueError(f"{path}: no vocabulary in its metadata")


def byte_of():
    """The byte each character of a token stands for (the byte-level BPE's table, GPT-2's: the printable bytes are
    themselves, the others the characters from 256 on)."""
    shown = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table, n = {chr(b): b for b in shown}, 0
    for b in range(256):
        if b not in shown:
            table[chr(256 + n)] = b
            n += 1
    return table


def pieces(tokens, vocab):
    """The text of each token; a token that is not whole characters by itself is joined to the next ones."""
    table, out, held = byte_of(), [], b""
    for t in tokens:
        word = vocab[t]
        held += bytes(table[ch] for ch in word) if all(ch in table for ch in word) else word.encode()
        try:
            out.append(held.decode("utf-8"))
            held = b""
        except UnicodeDecodeError:
            out.append("")
    return out


def text_of(prompt, answer, model):
    """a timeline's `prompt` of a request's tokens and its answer's, by the vocabulary of the model's file"""
    vocab = vocabulary(model)
    return {"tokens": len(prompt), "text": "".join(pieces(prompt, vocab)), "answer": pieces(answer, vocab)}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("tokens", help="a reference run's tokens.txt")
    p.add_argument("model", help="the model's GGUF file that holds its metadata")
    a = p.parse_args()
    with open(a.tokens) as f:
        first = f.readline().split()
        if first[:1] != ["prompt"]:
            raise SystemExit(f"{a.tokens}: its first line is not the prompt's tokens")
        prompt = [int(x) for x in first[1:]]
        answer = [int(line.split()[0]) for line in f if line.strip()]
    json.dump(text_of(prompt, answer, a.model), sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
