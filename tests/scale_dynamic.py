"""Checks by simulation that what one input costs a node does not grow with the network.

It runs the 20 x 16 layout with one, three and five copies of the model (320, 960 and 1600 nodes) for 120 s simulated,
with three quarters of the nodes killed at random at 30 s. The simulator counts the protocol's instructions on the host
(--protocol-cost).

  tests/scale_dynamic.py <simulate> <out dir>   exit 0 if, of each kind of input, the costliest takes at most
                                                MAX_GROWTH times as many instructions at 1600 nodes as at 320, and no
                                                input takes a device's core more than a tenth of a refresh interval;
                                                else 1, with each that does. A run's output is in <out dir>/<nodes>.txt,
                                                its events in <nodes>.events
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import line  # noqa: E402

COPIES = (1, 3, 5)
MAX_GROWTH = 1.5  # from the fewest nodes to the most
POLL_MS = 1000


def run(simulate, out, k):
    """Runs one simulation: the number of nodes, and ({kind of input: (most instructions of one, the device)}, the
    longest that one takes a device's core, in ms), or None if nothing was counted."""
    nodes = 320 * k
    args = [
        simulate,
        "--stages",
        "20",
        "--shards-per-stage",
        "16",
        "--replication",
        str(k),
        "--extra-nodes",
        "0",
        "--shards-per-node",
        "5",
        "--profile",
        str(ROOT / "simulator/profiles/qwen4-20x16.txt"),
        "--n-gen",
        "64",
        "--prompt",
        "7",
        "--loss",
        "0.001",
        "--fault",
        "killrand:0.75@30",
        "--seconds",
        "120",
        "--seed",
        "1",
        "--protocol-cost",
        "0",
        "--events",
        str(out / f"{nodes}.events"),
    ]
    (out / f"{nodes}.txt").write_text(subprocess.run(args, capture_output=True, text=True, cwd=ROOT).stdout)
    with open(out / f"{nodes}.events") as f:
        said = [x for x in map(line.read, (s for s in f if ": counts inputs " in s)) if x]
    max_instructions = {
        kind: max((x.values[kind], x.number) for x in said) for kind in (said[0].values if said else ())
    }
    if not max_instructions or not max_instructions["core_ns"][0]:
        return nodes, None
    ns, _ = max_instructions.pop("core_ns")
    return nodes, (max_instructions, ns / 1e6)


def main(simulate, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(COPIES)) as pool:
        got = dict(pool.map(lambda k: run(simulate, out, k), COPIES))
    errors = [f"{n} nodes: no instructions counted" for n, g in got.items() if not g]
    if errors:
        print(*errors, sep="\n")
        return 1
    min_node_count, max_node_count = min(got), max(got)
    for kind in got[min_node_count][0]:
        a, b = got[min_node_count][0][kind][0], got[max_node_count][0][kind][0]
        print(
            f"{kind}: an input's instructions at the most (and the device), "
            + ", ".join(f"{n} nodes {got[n][0][kind][0]} ({got[n][0][kind][1]})" for n in sorted(got))
        )
        if a and b > MAX_GROWTH * a:
            errors.append(
                f"{kind}: {b / a:.2f} times as many instructions at {max_node_count} nodes as at {min_node_count}"
            )
    for n, (_by, ms) in sorted(got.items()):
        if ms > POLL_MS / 10:
            errors.append(
                f"{n} nodes: an input costs a device's core {ms:.1f} ms, more than a tenth of a refresh interval"
            )
    print(*errors, sep="\n")
    return 1 if errors else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
