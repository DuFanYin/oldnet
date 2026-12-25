"""Draft. The memory with the values written to the storage: what the heaviest node holds.

Of the plan with one step kept and one in flight, the values kept and the checkpoints in memory go; come: the bytes
not yet written (U_w, chosen: about five chunks of a prompt's values, twice what the storage held up 0.3 s makes) and
the cells replay reads ahead (two of a prompt's chunk).
"""

from .. import facts, memory
from . import log_write

UNWRITTEN_MIB = 4.0  # chosen
AHEAD_CELLS = 2


def main():
    p = facts.plan(sets=("retention_steps=1", "steps_in_flight=1"), mem_mb=memory.BIG).heaviest()
    old = facts.plan(sets=("retention_steps=7", "steps_in_flight=24"), mem_mb=memory.BIG).heaviest()
    ahead = AHEAD_CELLS * 8 * log_write.LOGGED_35[1] / 35 / 2**20
    new = p["peak"] - p["kept"] - p["checkpoints"] + UNWRITTEN_MIB + ahead
    facts.head("the heaviest stage; MiB")
    facts.say("old_J24_K7_mib", f"{old['peak']:.2f}")
    facts.say("old_J1_K1_mib", f"{p['peak']:.2f}")
    facts.say("kept_values_mib", f"{p['kept']:.2f}", "one step kept: gone")
    facts.say("checkpoints_mib", f"{p['checkpoints']:.2f}", "gone")
    facts.say("read_ahead_mib", f"{ahead:.2f}")
    facts.say("logged_mib", f"{new:.1f}", "the values written to the storage")
    facts.say("logged_left_mib", f"{facts.device()['memory'] - new:.1f}")


if __name__ == "__main__":
    main()
