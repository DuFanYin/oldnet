"""Draft. The roster: a change told to every node. With no coordinator, by meetings alone: t ~ a T log3 N, a ~ 0.75
measured (a push and pull spread is log3 N rounds; here a fixed turn and answers that tell too make it shorter).
With a coordinator: within F / 2 and a meeting, whatever N.
"""

import math

from .. import facts, link

A_MEASURED = 0.75  # measured: 20 to 644 nodes, within a quarter


def main():
    T = link.settings()["poll_ms"] / 1e3
    facts.head(f"T {T:.0f} s; a {A_MEASURED} (measured)")
    for N in (20, 68, 260, 644, 1601):
        facts.say(f"roster_{N}_s", f"{A_MEASURED * T * math.log(N, 3):.1f}", "no coordinator")


if __name__ == "__main__":
    main()
