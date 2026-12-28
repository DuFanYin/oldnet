"""A snapshot: the bytes of a shard's KV cache at a position, by its stage's layers, as a file of it has them.

  a recurrent layer    its state, 131,072 bytes a shard, and its convolution's tail, 6,144: as many at any position
  an attention layer   its keys, values and index keys, 1,344 bytes a position
  layer 1's tables     their convolution's history, 294,912 bytes, whole on each shard of the stage
  the file             32 bytes, and 4 a position: its tokens

One layer of four is an attention layer: a stage of two layers has one or none. These are the bytes of the files real
nodes wrote, to the byte (20 x 16, 128 positions). Nothing takes snapshots: they are what one would cost.
"""

from . import facts

STATE, TAIL, HISTORY = 131072, 6144, 294912
POSITION, FILE_HEADER, TOKEN = 1344, 32, 4


def of_stage(g):
    """(bytes at any position, bytes a position)"""
    attention = g % 2
    return (2 - attention) * (STATE + TAIL) + (HISTORY if g == 0 else 0) + FILE_HEADER, attention * POSITION + TOKEN


def bytes_at(g, n):
    whole, each = of_stage(g)
    return int(whole + each * n)


def max_bytes(n):
    return max(bytes_at(g, n) for g in range(facts.layout()[0]))


def main():
    G, _, _ = facts.layout()
    n = int(facts.plan().settings["n_ctx"])
    facts.print_heading(f"{G} stages; {n} positions at the most")
    for g, stage in enumerate(facts.plan().stages):
        cache = (bytes_at(g, n) - FILE_HEADER - TOKEN * n) / 2**20
        assert abs(cache - stage["kv_cache"]) < 0.02, f"stage {g}: {cache:.2f} MiB, the plan says {stage['kv_cache']}"
    for name, g in (("stage0", 0), ("odd", 1), ("even", 2)):
        whole, each = of_stage(g)
        facts.say(f"{name}_bytes", f"{whole}+{each}n")
        facts.say(f"{name}_kb", ",".join(f"{bytes_at(g, m) / 1e3:.0f}" for m in (7, 1024, n)), f"at 7, 1024, {n}")


if __name__ == "__main__":
    main()
