"""Draft. Filling the log: a node whose storage is empty takes the values its stage shares of the others of its stage.

on the network   t_net = w n_0 b_sh 8 / min(D, m U): m givers, each on its link up, the taker's link down the bound
                 from m >= D / U on
written          t_wr = n_0 (n_sh e + b_sh / R)
the stage gone   no node has a cell: the stage computes its steps again as it would, n_0 t_stage
"""

from .. import facts, link, token_time
from . import log_write

SHARED_VALUES = 3  # values a cell takes of the stage


def main():
    G, P, S = facts.layout()
    dev = facts.device()
    up, down = dev["link_up_mbit"] * 1e6 / 8, dev["link_down_mbit"] * 1e6 / 8
    b_sh = log_write.LOGGED_35[0] / 35  # what a cell shares with its stage: stage 0's cell, which is all shared
    w = link.wire_bytes(b_sh) / b_sh
    n0 = 2048
    e, R = dev["storage_ms"] / 1e3, dev["storage_mbs"] * 1e6
    facts.head(f"{G} x {P}; {n0} cells; a cell shares {b_sh / 1e3:.0f} KB")
    for m in (P - 1, 1):
        facts.say(f"fill_net_m{m}_s", f"{w * n0 * b_sh / min(down, m * up):.1f}", f"{m} givers")
    t_wr = n0 * (SHARED_VALUES * e + b_sh / R)
    facts.say("fill_written_s", f"{t_wr:.1f}")
    facts.say("own_storage_s", f"{link.load_s() + 2 * t_wr:.1f}", "loaded, written, read")
    facts.say("stage_gone_min", f"{(n0 - 7) * token_time.MEASURED_DEFAULT_S / G / 60:.1f}", "its steps again")


if __name__ == "__main__":
    main()
