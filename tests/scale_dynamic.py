"""What one event costs a device's core as the network grows, run: the target layout (20 x 16) with one, three and five
copies of the model (320, 960, 1600 nodes), three quarters of the nodes killed at random at 30 s, 120 s simulated, the
protocol's own work counted on the host (simulate --protocol-cost). tests/scale_bounds.py checks the code for what
walks the nodes; this, what runs: the periods and the decisions after a mass kill included.

  tests/scale_dynamic.py <simulate> <out dir>   exit 0 if one input's instructions at the most (any device, by the
                                                input's kind) grow less than half from 320 nodes to 1600, and the most
                                                one input costs a device's core is under a tenth of a refresh interval;
                                                else each that does not hold, and exit 1. <out dir>/<nodes>.txt: each
                                                run's output; <nodes>.events: its events (device/line.h), whose lines
                                                `counts inputs`, one a node, are what is read
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiments import line  # noqa: E402

COPIES = (1, 3, 5)
GROWTH_MOST = 1.5	# from the fewest nodes to the most
POLL_MS = 1000


def run(simulate, out, k):
    """(how many nodes, ({an input's kind: (its instructions at the most, the device)}, the longest on a device's core,
    ms), or None when nothing was counted)"""
    nodes = 320 * k
    args = [simulate, "--stages", "20", "--shards-per-stage", "16", "--replication", str(k),
            "--extra-nodes", "0", "--shards-per-node", "5",
            "--profile", str(ROOT / "simulator/profiles/qwen4-20x16.txt"), "--n-gen", "64", "--prompt", "7",
            "--loss", "0.001", "--fault", "killrand:0.75@30", "--seconds", "120", "--seed", "1", "--protocol-cost", "0",
            "--events", str(out / f"{nodes}.events")]
    (out / f"{nodes}.txt").write_text(subprocess.run(args, capture_output=True, text=True, cwd=ROOT).stdout)
    with open(out / f"{nodes}.events") as f:
        said = [x for x in map(line.read, (s for s in f if ": counts inputs " in s)) if x]
    most = {kind: max((x.values[kind], x.number) for x in said) for kind in (said[0].values if said else ())}
    if not most or not most["core_ns"][0]:
        return nodes, None
    ns, _ = most.pop("core_ns")
    return nodes, (most, ns / 1e6)


def main(simulate, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(len(COPIES)) as pool:
        got = dict(pool.map(lambda k: run(simulate, out, k), COPIES))
    errors = [f"{n} nodes: no instructions counted" for n, g in got.items() if not g]
    if errors:
        print(*errors, sep="\n")
        return 1
    least, most = min(got), max(got)
    for kind in got[least][0]:
        a, b = got[least][0][kind][0], got[most][0][kind][0]
        print(f"{kind}: an input's instructions at the most (and the device), " +
              ", ".join(f"{n} nodes {got[n][0][kind][0]} ({got[n][0][kind][1]})" for n in sorted(got)))
        if a and b > GROWTH_MOST * a:
            errors.append(f"{kind}: {b / a:.2f} times as many instructions at {most} nodes as at {least}")
    for n, (_by, ms) in sorted(got.items()):
        if ms > POLL_MS / 10:
            errors.append(f"{n} nodes: an input costs a device's core {ms:.1f} ms, more than a tenth of a refresh "
                          "interval")
    print(*errors, sep="\n")
    return 1 if errors else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
