"""The emulator's command line: bring up and drive a set of emulated small nodes.

Run inside the swarm container as root, from the repository's root:
  docker exec -u root swarm uv run -m sim cginit --test 30   # once per container: delegate cgroup controllers
  docker exec -u root swarm uv run -m sim up configs/star8.toml
  docker exec -u root swarm uv run -m sim status
  docker exec -u root swarm uv run -m sim exec 3 -- ping -c 3 10.1.0.1
  docker exec -u root swarm uv run -m sim exec all -- hostname -I
  docker exec -u root swarm uv run -m sim down
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sim import ACTIVE, CG_OK, STATE, cgroup, give_back, launch, need_root, netem, netns, rdt
from sim import cpus as cpumod
from sim import topo as topomod

PROG = "sim"


def die(msg):
    sys.exit(f"{PROG}: {msg}")


def load_active():
    if not ACTIVE.exists():
        die(f"nothing is up (no {ACTIVE})")
    return json.loads(ACTIVE.read_text())


def load_topo(path):
    cpus_s, mem = cgroup.limits()
    allowed = cpumod.parse_list(cpus_s)
    try:
        return topomod.load(path, {"cpus": allowed, "memory": mem}, cpumod.topology(allowed))
    except (topomod.ConfigError, OSError) as e:
        die(f"{path}: {e}")


def cmd_check(args):
    t = load_topo(args.config)
    shape = t["topology"]
    if shape == "tree":
        shape += f" ({t['groups']} groups of {t['group_size']})"
    p, c = t["profile"], t["cpu"]
    print(f"{t['name']}: ok: {len(t['nodes'])} nodes, {shape}, profile {p['name']} "
          f"({p['cpu']:g} CPU, {p['memory'] >> 20} MiB), cpu {c['mode']}/{c['placement']} on {c['cpus']}, "
          f"slice {c['slice_us'] or 'default'} us, dilation {t['dilation']:g}")
    if t.get("head"):
        h = t["head"]
        print(f"head: node 0 is {h['name']} ({h['cpu']:g} CPU, {h['memory'] >> 20} MiB) on CPU {t['nodes'][0]['cpus']}")
    if t.get("rdt"):
        g = t["rdt"]["groups"]
        caps = sorted({v["gbs"] for x in g for v in x["domains"].values()})
        print(f"rdt: {len(g)} resctrl groups, memory bandwidth {', '.join(f'{c:g}' for c in caps)} GB/s per running "
              f"node, L3 {t['rdt']['l3_ways'] * 2} MB per group")
    if t["dilation"] != 1:
        print(f"tc shapes access {t['shaping']['access']}" +
              (f", uplink {t['shaping']['uplink']}" if t["shaping"]["uplink"] else ""))
    for w in t["warnings"]:
        print(f"warning: {w}")


def cmd_cginit(args):
    need_root(PROG)
    if args.undo:
        cgroup.undo()
        print("cgroup delegation undone")
    elif args.test:
        STATE.mkdir(parents=True, exist_ok=True)
        give_back(STATE)
        sys.exit(0 if cgroup.init_test(CG_OK, args.test) else 1)
    else:
        cgroup.init()
        print("cgroup delegation on")


def cmd_up(args):
    need_root(PROG)
    if not cgroup.is_ready():
        die("cgroup controllers are not delegated: run cginit --test 30 first")
    topo = load_topo(args.config)
    for w in topo["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    names, links = netns.existing()
    if names or links or ACTIVE.exists():
        die(f"already up ({len(names)} namespaces, {len(links)} bridges and veths): run down first")
    launch.build()

    run_dir = STATE / topo["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    try:
        netns.up(topo)
        t1 = time.monotonic()
        netem.apply(topo)
        t2 = time.monotonic()
        cgroup.create(topo)
        if topo.get("rdt"):
            rdt.destroy()           # leftovers of a run that did not come down cleanly
            rdt.create(topo)
        t3 = time.monotonic()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        print(f"{PROG}: bring-up failed, cleaning up\n{e}", file=sys.stderr)
        cgroup.destroy()
        rdt.destroy()
        netns.down()
        sys.exit(1)

    state = {"config": str(Path(args.config).resolve()), "run_dir": str(run_dir),
             "started": time.strftime("%Y-%m-%d %H:%M:%S"),
             "timing_s": {"netns": round(t1 - t0, 3), "shape": round(t2 - t1, 3), "cgroup": round(t3 - t2, 3)},
             "topo": topo}
    (run_dir / "state.json").write_text(json.dumps(state, indent=1))
    (run_dir / "hosts.tsv").write_text(
        "".join(f"{n['id']}\t{n['ns']}\t{n['ip']}\t{n['group']}\t{n['cpus']}\n" for n in topo["nodes"]))
    ACTIVE.write_text(json.dumps(state, indent=1))
    give_back(STATE)
    print(f"{topo['name']}: {len(topo['nodes'])} nodes up in {t3 - t0:.2f} s "
          f"(namespaces {t1 - t0:.2f} s, shaping {t2 - t1:.2f} s, cgroups {t3 - t2:.2f} s); "
          f"addresses in {run_dir}/hosts.tsv")


def cmd_down(args):
    need_root(PROG)
    n_cg = cgroup.destroy()
    n_rdt = rdt.destroy()
    n_ns, n_br = netns.down()
    if ACTIVE.exists():
        ACTIVE.unlink()
    print(f"removed {n_cg} node cgroups, {n_rdt} resctrl groups, {n_ns} namespaces and {n_br} bridges")


def cmd_status(args):
    names, links = netns.existing()
    if not ACTIVE.exists():
        print(f"nothing recorded as up; found {len(names)} namespaces, {len(links)} bridges and veths")
        return
    st = json.loads(ACTIVE.read_text())
    t = st["topo"]
    want = {n["ns"] for n in t["nodes"]}
    missing = sorted(want - set(names), key=lambda s: int(s[3:]))
    print(f"{t['name']}: {len(t['nodes'])} nodes, {t['topology']}, {t['impl']}, up since {st['started']}")
    print(f"profile {t['profile']['name']}: {t['profile']['cpu']:g} CPU, {t['profile']['memory'] >> 20} MiB; "
          f"cpu {t['cpu']['mode']}/{t['cpu']['placement']} on {t['cpu']['cpus']}")
    print(f"access link: {t['access']}" + (f"; uplink: {t['uplink']}" if t.get("uplink") else ""))
    if t.get("dilation", 1) != 1:
        print(f"time dilation {t['dilation']:g}: tc shapes {t['shaping']}")
    print(f"namespaces present {len(want) - len(missing)}/{len(want)}" +
          (f", missing {missing[:10]}" if missing else ""))


def select(nodes, target):
    """'all', a node id, a namespace name, or a range like 0-7."""
    if target == "all":
        return nodes
    by_id = {n["id"]: n for n in nodes}
    try:
        if "-" in target:
            a, b = (int(x) for x in target.split("-", 1))
            return [by_id[i] for i in range(a, b + 1)]
        i = int(target[3:]) if target.startswith("swn") else int(target)
        return [by_id[i]]
    except (ValueError, KeyError):
        die(f"no such node or range: {target}")


def cmd_exec(args):
    need_root(PROG)
    st = load_active()
    if not args.cmd:
        die("give a command after --")
    launch.build()
    topo = st["topo"]
    picked = select(topo["nodes"], args.target)
    if len(picked) == 1:
        sys.exit(launch.exit_code(subprocess.run(launch.argv(topo, picked[0], args.cmd)).returncode))

    out_dir = Path(st["run_dir"]) / "exec" / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    def one(n):
        with open(out_dir / f"{n['ns']}.out", "w") as f:
            return n, launch.exit_code(subprocess.run(launch.argv(topo, n, args.cmd),
                                                      stdout=f, stderr=subprocess.STDOUT).returncode)

    with ThreadPoolExecutor(max_workers=min(64, len(picked))) as ex:
        results = list(ex.map(one, picked))
    failed = [n["ns"] for n, rc in results if rc != 0]
    print(f"{len(picked)} nodes, {len(failed)} failed{': ' + ' '.join(failed[:20]) if failed else ''}; "
          f"output in {out_dir}")
    give_back(out_dir.parent)
    if args.print:
        for n, _ in results:
            for line in (out_dir / f"{n['ns']}.out").read_text().splitlines():
                print(f"{n['ns']}: {line}")
    sys.exit(1 if failed else 0)


def main():
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    p = sub.add_parser("up", help="bring up the nodes described by a config")
    p.add_argument("config")
    p.set_defaults(fn=cmd_up)
    p = sub.add_parser("check", help="check a config against the container's limits, change nothing")
    p.add_argument("config")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("cginit", help="delegate cgroup controllers to the nodes (once per container)")
    p.add_argument("--test", type=int, metavar="SECONDS",
                   help=f"undo again unless a new docker exec creates {CG_OK} within SECONDS")
    p.add_argument("--undo", action="store_true", help="put the container's cgroup back")
    p.set_defaults(fn=cmd_cginit)
    sub.add_parser("down", help="remove every swarm node, namespace and bridge").set_defaults(fn=cmd_down)
    sub.add_parser("status", help="what is up").set_defaults(fn=cmd_status)
    p = sub.add_parser("exec", help="run a command in one node, a range or all: exec <target> [--print] -- <command>")
    p.add_argument("target", help="all, a node id, swnN, or a range like 0-7")
    p.add_argument("--print", action="store_true", help="print every node's output, prefixed")
    p.set_defaults(fn=cmd_exec)
    argv = sys.argv[1:]
    cmd = []
    if "--" in argv:  # everything after -- is the command to run in the nodes
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    args = ap.parse_args(argv)
    args.cmd = cmd
    args.fn(args)


if __name__ == "__main__":
    main()
