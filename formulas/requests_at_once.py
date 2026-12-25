"""Requests at once: what a lane more costs a node.

Every item of the memory but the weights' ranges is a lane's (times the lanes L); a lane's link and core are shared.
How long L requests at once take has no formula. Here, the plan's: the heaviest node with two lanes, one step kept and
one in flight, and what one lane leaves of 200 MiB.
"""

from . import facts


def main():
    G, P, S = facts.layout()
    facts.head(f"{G} x {P}, each node storing {facts.STORE} shards; MiB")
    two = facts.plan(sets=("requests_at_once=2", "steps_in_flight=1", "retention_steps=1")).heaviest()
    facts.say("two_lanes_peak_mib", f"{two['peak']:.2f}", "two lanes, one step kept, one in flight")
    left = facts.device()["memory"] - facts.plan().heaviest()["peak"]
    facts.say("one_lane_left_mib", f"{left:.2f}", "one lane: what is left of the node's memory")


if __name__ == "__main__":
    main()
