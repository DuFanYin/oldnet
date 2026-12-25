"""Draft. Writing the log: a cell a step, its bytes, its time on the storage, what a token pays for it.

  a cell, a middle stage   c_t (2 b_H + b_s + n_own b_s + b_s): what the stage before handed on and its handoff's sum,
                           the stage's own all-reduces' sums, what it hands on and its handoff's partial sum
  a cell written           n_v e + b_cell / R (e an access, R the storage's rate)
  a token pays             G n_v x_n: the core taking each "written" (the protocol's work on a note)
  a request's log          n b_cell(c_t = 1)
Measured: the logs' bytes on the target layout, 35 tokens (the rules ask a cell to keep every own all-reduce's sum;
the measured middle stage's are one sum's: n_own 1).
"""

from .. import facts, token_time

LOGGED_35 = (1721092, 3155464, 2139152)  # bytes: stage 0's, a middle stage's and the last's log, 35 tokens, measured
VALUES = (4, 5, 5)  # values a cell writes, as measured: stage 0, a middle stage, the last


def main():
    p, dev = facts.profile(), facts.device()
    G = int(p["stages"])
    b_H, b_s = p["handed_bytes"], p["partial_bytes"]
    n_own = len(p["allreduce"][1])
    e, R = dev["storage_ms"] / 1e3, dev["storage_mbs"] * 1e6
    facts.head(f"{G} stages; the storage {dev['storage_mbs']:.0f} MB/s, {dev['storage_ms']} ms an access")
    facts.say(
        "cell_middle_rules_bytes", f"{2 * b_H + b_s + n_own * b_s + b_s:.0f}", f"n_own {n_own}, as the rules have it"
    )
    facts.say("cell_middle_one_sum_bytes", f"{2 * b_H + 3 * b_s:.0f}", "one own sum, as measured")
    measured = [b / 35 for b in LOGGED_35]
    for name, b, nv in zip(("stage0", "middle", "last"), measured, VALUES, strict=True):
        facts.say(f"write_{name}_decode_ms", f"{(nv * e + b / R) * 1e3:.1f}")
    b, nv = measured[1], VALUES[1]
    facts.say("write_middle_chunk_ms", f"{(nv * e + 8 * b / R) * 1e3:.1f}", "a prompt's chunk of 8")
    facts.say("storage_share_decode", f"{100 * (nv * e + b / R) / token_time.MEASURED_DEFAULT_S:.3f}%")
    facts.say("token_pays_ms", f"{G * nv * facts.core_ms(p['work_noted']):.2f}", "the core taking the notes")
    for name, b in zip(("stage0", "middle", "last"), measured, strict=True):
        facts.say(f"log_2048_{name}_mb", f"{2048 * b / 1e6:.0f}")


if __name__ == "__main__":
    main()
