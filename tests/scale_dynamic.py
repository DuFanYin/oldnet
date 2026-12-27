"""What one event costs a device's core as the network grows, run: the target layout (20 x 16) with one, three and five
copies of the model (320, 960, 1600 nodes), three quarters of the nodes killed at random at 30 s, 120 s simulated, the
protocol's own work counted on the host (simulate --protocol-cost). tests/scale_bounds.py checks the code for what
walks the nodes; this, what runs: the periods and the decisions after a mass kill included.

  tests/scale_dynamic.py <simulate> <out dir>   exit 0 if one input's instructions at the most (any device, by the
                                                input's kind) grow less than half from 320 nodes to 1600, and the most
                                                one input costs a device's core is under a tenth of a poll period;
                                                else each that does not hold, and exit 1. <out dir>/<nodes>.txt: each
                                                run's output
"""
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COPIES = (1, 3, 5)
GROWTH_MOST = 1.5	# from the fewest nodes to the most
POLL_MS = 1000
# protocol-cost at the most: an input's instructions, a message M (device D), a piece P (device D), a bulk piece B
# (device D), a tick T (device D), a call C (device D), a link call L (device D), a note N (device D); on a device's
# core X ms at the most
ONE = r"(\d+) \(device (-?\d+)\)"
MOST = re.compile(rf"^protocol-cost at the most: an input's instructions, a message {ONE}, a piece {ONE}, "
                  rf"a bulk piece {ONE}, "
                  rf"a tick {ONE}, a call {ONE}, a link call {ONE}, a note {ONE}; "
                  r"on a device's core ([\d.]+) ms at the most", re.M)
KINDS = ("message", "piece", "bulk piece", "tick", "call", "link call", "note")


def run(simulate, out, k):
    nodes = 320 * k
    args = [simulate, "--stages", "20", "--P", "16", "--replication", str(k), "--spares", "0", "--store", "5",
            "--profile", str(ROOT / "simulator/profiles/qwen4-20x16.txt"), "--n-gen", "64", "--prompt", "7",
            "--loss", "0.001", "--fault", "killrand:0.75@30", "--seconds", "120", "--seed", "1", "--protocol-cost", "0"]
    text = subprocess.run(args, capture_output=True, text=True, cwd=ROOT).stdout
    (out / f"{nodes}.txt").write_text(text)
    m = MOST.search(text)
    if not m:
        return nodes, None
    g = m.groups()
    return nodes, ({k: (int(g[2 * i]), int(g[2 * i + 1])) for i, k in enumerate(KINDS)}, float(g[2 * len(KINDS)]))


def main(simulate, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(COPIES)) as pool:
        got = dict(pool.map(lambda k: run(simulate, out, k), COPIES))
    errors = [f"{n} nodes: no protocol-cost at the most (no instructions counted?)" for n, g in got.items() if not g]
    if errors:
        print(*errors, sep="\n")
        return 1
    least, most = min(got), max(got)
    for kind in KINDS:
        a, b = got[least][0][kind][0], got[most][0][kind][0]
        print(f"{kind}: an input's instructions at the most (and the device), " +
              ", ".join(f"{n} nodes {got[n][0][kind][0]} ({got[n][0][kind][1]})" for n in sorted(got)))
        if a and b > GROWTH_MOST * a:
            errors.append(f"{kind}: {b / a:.2f} times as many instructions at {most} nodes as at {least}")
    for n, (_by, ms) in sorted(got.items()):
        if ms > POLL_MS / 10:
            errors.append(f"{n} nodes: an input costs a device's core {ms:.1f} ms, more than a tenth of a poll period")
    print(*errors, sep="\n")
    return 1 if errors else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
