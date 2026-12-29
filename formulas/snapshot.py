"""A snapshot: the bytes of a shard's KV cache at a position, by its stage's layers, as a storage has it.

  a recurrent layer    its state, 131,072 bytes a shard, and its convolution's tail, 6,144: as many at any position
  an attention layer   its keys, values and index keys, 1,344 bytes a position
  layer 1's tables     their convolution's history, 294,912 bytes, whole on each shard of the stage
  the file             40 bytes, and 4 a position: its tokens

One layer of four is an attention layer: a stage of two layers has one or none. The sizes are the profile's
(model-info --sim-profile), which has them as the planning does (planning/stage.h): a real node's file is as long.
"""

from . import facts

FILE_HEADER, TOKEN = 40, 4


def of_stage(g: int) -> tuple[int, int]:
    """(bytes at any position, bytes a position)"""
    profile = facts.profile()
    return int(profile["snapshot_bytes"][g]), int(profile["snapshot_position_bytes"][g])


def bytes_at(g: int, n: int) -> int:
    whole, each = of_stage(g)
    return int(whole + each * n)


def max_bytes(n: int) -> int:
    return max(bytes_at(g, n) for g in range(facts.layout()[0]))


def main() -> None:
    G, _, _ = facts.layout()
    n = int(facts.plan().settings["n_ctx"])
    facts.print_heading(f"{G} stages; {n} positions at the most")
    for g, stage in enumerate(facts.plan().stages):
        cache = bytes_at(g, n) - FILE_HEADER - TOKEN * n
        assert abs(cache - stage["kv_cache"]) < 0.02 * 2**20, f"stage {g}: {cache}, the plan says {stage['kv_cache']}"
    for name, g in (("stage0", 0), ("odd", 1), ("even", 2)):
        whole, each = of_stage(g)
        facts.say(f"{name}_bytes", f"{whole}+{each}n")
        facts.say(f"{name}_kb", ",".join(f"{bytes_at(g, m) / 1e3:.0f}" for m in (7, 1024, n)), f"at 7, 1024, {n}")


if __name__ == "__main__":
    main()
