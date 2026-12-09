"""The drill's matrix (docs/drill.md): scenarios x seeds of swarm-drill, several at a time, one row of
a table for each scenario. A run is hundreds of protocol cores in one process with a made-up network
and virtual time (swarm/drill/), so a matrix of hundreds of runs is minutes on one machine.

  docker exec swarm python3 -m lab.drill                         # every scenario, 8 seeds, 512 nodes
  docker exec swarm python3 -m lab.drill --seeds 100 kill-50 half-5s
  docker exec swarm python3 -m lab.drill --nodes 1024 --seeds 32 --jobs 16
  docker exec swarm python3 -m lab.drill --list

A run passes when every request got its tokens, the same tokens as the run without faults; no core
logged WRONG; the members of a seat that ended a sequence at its end did so with the same state;
and after the faults every seat has one primary and its copies again. The table gives, for each
scenario: runs passed, the longest pause between two tokens (median and worst over the seeds), how
often a sequence was computed again from its start, seats claimed, and seats kept by the node that
had their state (two primaries settled). A run that fails is listed with its command; its output,
with where each sequence waits if it did not finish, is in runs/drill/<stamp>/.
"""
import argparse
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DRILL = ROOT / "build" / "swarm-drill"
SEATS = 224                 # 14 groups x 16
LEAF = 32                   # nodes on an access switch


def scenarios(n):
    """{name: [fault specs]} for a run of n nodes; faults begin at 20 s, in the middle of decoding"""
    half, third, mid = n // 2, n // 3, 16 * 7 + 3
    halves = f"part:{half}-{n - 1}"
    two = f"sever:{LEAF}-{2 * LEAF - 1}|{2 * LEAF}-{3 * LEAF - 1}"
    leaf3 = [f"kill:{i}@20" for i in range(3 * LEAF, 4 * LEAF)]
    return {
        "none": [],
        "kill-primary": [f"kill:{mid}@20"],
        "kill-owner": ["kill:0@20"],
        "lose-seat": [f"kill:{mid}@20", f"kill:{SEATS + mid}@20"],
        "kill-10": ["killrand:0.10@20"],
        "kill-25": ["killrand:0.25@20"],
        "kill-50": ["killrand:0.50@20"],
        "kill-waves": ["killrand:0.10@20", "killrand:0.10@40", "killrand:0.10@60"],
        "leaf-killed": leaf3,
        "leaf-5s": ["leaf:3@20-25"],
        "core-2s": ["core@20-22"],
        "core-10s": ["core@20-30"],
        "half-5s": [halves + "@20-25"],
        "half-60s": [halves + "@20-80"],
        "minority-30s": [f"part:{third}-{n - 1}@20-50"],      # the client's side is a third of the nodes
        "sever-5s": [two + "@20-25"],
        "sever-60s": [two + "@20-80"],
        "flap": [f"flap:{mid}@20-40/1"],
        "stop-2s": [f"stop:{mid}@20-22"],
        "kill-then-half": ["killrand:0.25@20", halves + "@30-40"],
    }


def one(args, name, faults, seed, out):
    cmd = [str(DRILL), "--spares", str(args.nodes - 2 * SEATS), "--requests", str(args.requests),
           "--n-gen", str(args.n_gen), "--seconds", str(args.seconds), "--settle", "90", "--redundancy",
           "--seed", str(seed)]
    for f in faults:
        cmd += ["--fault", f]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout,
                           preexec_fn=lambda: __import__("resource").setrlimit(__import__("resource").RLIMIT_CORE, (0, 0)))
        text, code = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        text, code = (e.stdout or b"").decode(errors="replace") + "\ndrill: timed out\n", -1
    (out / f"{name}_{seed}.log").write_text(" ".join(cmd) + "\n" + text)
    r = {"name": name, "seed": seed, "code": code, "cmd": " ".join(cmd), "wall": time.time() - t0}
    for line in text.splitlines():
        if line.startswith("drill-result:"):
            for kv in line.split()[1:]:
                k, _, v = kv.partition("=")
                r[k] = v
    return r


def num(r, k):
    try:
        return float(r.get(k, 0))
    except ValueError:
        return 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="scenarios (default: all)")
    ap.add_argument("--nodes", type=int, default=512)
    ap.add_argument("--seeds", type=int, default=8, help="seeds 1..N for each scenario")
    ap.add_argument("--first-seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=8, help="runs at a time")
    ap.add_argument("--requests", type=int, default=2)
    ap.add_argument("--n-gen", type=int, default=16)
    ap.add_argument("--seconds", type=int, default=1200, help="virtual seconds a run may take")
    ap.add_argument("--timeout", type=int, default=3600, help="real seconds a run may take")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.nodes < 2 * SEATS:
        sys.exit(f"lab.drill: {2 * SEATS} nodes at least (two for each of {SEATS} seats)")
    table = scenarios(args.nodes)
    if args.list:
        for k, v in table.items():
            print(f"{k:16s} {' '.join(v[:3])}{' ...' if len(v) > 3 else ''}")
        return
    names = args.names or list(table)
    for k in names:
        if k not in table:
            sys.exit(f"lab.drill: no scenario {k} (--list)")
    if not DRILL.exists():
        sys.exit(f"lab.drill: {DRILL} is not built")
    out = ROOT / "runs" / "drill" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    ref = one(args, "reference", [], 1, out)        # the tokens every run must give
    if ref.get("done") != "1" or "tokens" not in ref:
        sys.exit(f"lab.drill: the run without faults did not finish: {out}/reference_1.log")
    print(f"lab.drill: {args.nodes} nodes, {len(names)} scenarios x {args.seeds} seeds, {args.jobs} at a time; "
          f"output in {out}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(one, args, k, table[k], s, out) for k in names for s in seeds]
        res = [f.result() for f in futs]
    print(f"{'scenario':16s} {'passed':>8s} {'pause median':>13s} {'worst':>8s} {'computed again':>15s} "
          f"{'claimed':>8s} {'kept':>6s}")
    bad = []
    for k in names:
        rs = [r for r in res if r["name"] == k]
        ok = [r for r in rs if r["code"] == 0 and r.get("tokens") == ref["tokens"]]
        bad += [r for r in rs if r not in ok]
        pauses = [num(r, "pause_s") for r in rs]
        again = [int(num(r, "computed_again")) for r in rs]
        print(f"{k:16s} {len(ok):>4d}/{len(rs):<3d} {statistics.median(pauses):>11.2f} s {max(pauses):>6.2f} s "
              f"{min(again):>7d}-{max(again):<7d} {int(max(num(r, 'claims') for r in rs)):>8d} "
              f"{int(max(num(r, 'keeps_its_seat') for r in rs)):>6d}", flush=True)
    print(f"lab.drill: {len(res) - len(bad)} of {len(res)} runs passed in {time.time() - t0:.0f} s")
    for r in bad:
        why = ("timed out" if r["code"] == -1 else "did not finish" if r.get("done") != "1" else
               "other tokens" if r.get("tokens") != ref["tokens"] else
               f"wrong {r.get('wrong')}, ends not agreeing {r.get('ends_bad')}, not converged {r.get('unconverged')}")
        print(f"  FAIL {r['name']} seed {r['seed']}: {why}\n    {r['cmd']}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
