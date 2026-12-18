"""The emulator's command line: bring up and drive a set of emulated small nodes.

Run inside the container as root, from the repository's root:
  docker exec -u root oldnet uv run -m emulator cginit --test 30   # once per container: delegate cgroup controllers
  docker exec -u root oldnet uv run -m emulator check --graph   # what the reference config would make
  docker exec -u root oldnet uv run -m emulator up              # or up <config.toml>
  docker exec -u root oldnet uv run -m emulator status
  docker exec -u root oldnet uv run -m emulator exec 3 -- ping -c 3 10.1.0.1
  docker exec -u root oldnet uv run -m emulator exec all -- hostname -I
  docker exec -u root oldnet uv run -m emulator down
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from emulator import (
    ACTIVE,
    CG_OK,
    STATE,
    cgroup,
    give_back,
    harness,
    launch,
    lifecycle,
    need_root,
    netns,
    runs_dir,
    verify,
)
from emulator.stats import fmt_list

PROG = "emulator"


def die(msg):
    sys.exit(f"{PROG}: {msg}")


def load_active():
    if not ACTIVE.exists():
        die(f"nothing is up (no {ACTIVE})")
    return json.loads(ACTIVE.read_text())


def load_cluster(path):
    """the config at path, or without one the reference config (emulator/harness.py, tree32())"""
    try:
        return lifecycle.load_cluster(path) if path else lifecycle.cluster_of(harness.tree32())
    except lifecycle.RefusedError as e:
        die(str(e))


def config_path(path):
    """the config at path, or the reference config written under runs/emulator-up/ to bring up"""
    if path:
        return path
    cfg = harness.tree32()
    out = runs_dir(STATE) / f"{cfg['name']}.toml"
    out.write_text(harness.to_toml(cfg))
    give_back(out)
    return out


def describe(t):
    """the topology in a few words"""
    if t["topology"] == "star":
        return "star"
    sizes = sorted({sum(1 for n in t["nodes"] if n["leaf"] == x) for x in range(t["leaves"])})
    of = f"{sizes[0]}" if len(sizes) == 1 else f"{sizes[0]}-{sizes[-1]}"
    return f"tree ({t['leaves']} access switches of {of} nodes)"


def print_graph(t):
    for s in t["switches"]:
        print(f"switch {s['name']}" + (f": segment {s['subnet']}, gateway {s['gateway']}, querier {s['querier']}"
                                       if "subnet" in s else ""))
    for ln in t["links"]:
        a, b = ln["ends"]
        if ln["kind"] == "fabric":
            print(f"fabric link {a['ns']}/{a['dev']} {a['ip']} - {b['ns']}/{b['dev']} {b['ip']}: "
                  f"{ln['link']['rate']} {ln['link']['delay']}")
    for sw, table in t["routes"].items():
        for prefix, hop in table.items():
            print(f"route in {sw}: {prefix} via {hop}")
    for n in t["nodes"]:
        print(f"node {n['id']} ({n['ns']}): {n['ip']}/{t['prefixlen']} under leaf{n['leaf']}, gateway {n['gateway']}")


def cmd_check(args):
    t = load_cluster(args.config)
    shape = describe(t)
    p, c = t["profile"], t["cpu"]
    print(f"{t['name']}: ok: {len(t['nodes'])} nodes, {shape}, profile {p['name']} "
          f"({p['cpu']:g} CPU, {p['memory'] >> 20} MiB), cpu {c['mode']}/{c['placement']} on {c['cpus']}, "
          f"slice {c['slice_us'] or 'default'} us, dilation {t['dilation']:g}")
    if t.get("rdt"):
        g = t["rdt"]["groups"]
        caps = sorted({v["gbs"] for x in g for v in x["racks"].values()})
        print(f"rdt: {len(g)} resctrl groups, memory bandwidth {', '.join(f'{c:g}' for c in caps)} GB/s per running "
              f"node, L3 {t['rdt']['l3_ways'] * 2} MB per group")
    if t.get("burn"):
        print(f"burn: a burner on each of the nodes' {len(t['burn'])} CPUs ({fmt_list(t['burn'])}), in nodes/burn<cpu>")
    shaped = {ln["kind"]: ln["shaping"] for ln in t["links"]}
    for kind in ("access", "fabric"):
        if t[kind]:
            dil = f"; tc shapes them as {shaped[kind]} (time dilation {t['dilation']:g})" if t["dilation"] != 1 else ""
            print(f"{kind} links {t[kind]}{dil}")
    for w in t["warnings"]:
        print(f"warning: {w}")
    if args.graph:
        print_graph(t)


def cmd_cginit(args):
    need_root(PROG)
    if args.undo:
        cgroup.undo()
        print("cgroup delegation undone")
    elif args.test:
        runs_dir(STATE)
        sys.exit(0 if cgroup.init_test(CG_OK, args.test) else 1)
    else:
        cgroup.init()
        print("cgroup delegation on")


def cmd_up(args):
    need_root(PROG)
    try:
        lifecycle.up(config_path(args.config))
    except lifecycle.RefusedError as e:
        die(str(e))
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        die(f"bring-up failed: {e}")


def cmd_down(args):
    need_root(PROG)
    try:
        lifecycle.down()
    except lifecycle.NotDownError as e:
        die(str(e))


def cmd_status(args):
    names = netns.existing()
    if not ACTIVE.exists():
        burners = cgroup.burners()
        print(f"nothing recorded as up; found {len(names)} namespaces" +
              (f", burners' cgroups on CPUs {fmt_list(burners)}" if burners else ""))
        return
    st = json.loads(ACTIVE.read_text())
    t = st["cluster"]
    want = [n["ns"] for n in t["nodes"]] + [s["name"] for s in t["switches"]]
    have = set(names)
    missing = [x for x in want if x not in have]
    print(f"{t['name']}: {len(t['nodes'])} nodes, {describe(t)}, {t['impl']}, up since {st['started']}")
    print(f"profile {t['profile']['name']}: {t['profile']['cpu']:g} CPU, {t['profile']['memory'] >> 20} MiB; "
          f"cpu {t['cpu']['mode']}/{t['cpu']['placement']} on {t['cpu']['cpus']}")
    print(f"access links: {t['access']}" + (f"; fabric links: {t['fabric']}" if t["fabric"] else "") +
          (f"; time dilation {t['dilation']:g}" if t["dilation"] != 1 else ""))
    print(f"namespaces present {len(want) - len(missing)}/{len(want)}" +
          (f", missing {missing[:10]}" if missing else ""))
    burners = cgroup.burners()
    if t.get("burn") or burners:
        idle = sorted(c for c, pids in burners.items() if not pids)
        absent = sorted(set(t.get("burn", [])) - set(burners))
        print(f"burners: {len(burners) - len(idle)} running of {len(t.get('burn', []))} "
              f"({fmt_list(t.get('burn', []))})" + (f", none on {fmt_list(idle)}" if idle else "") +
              (f", no cgroup on {fmt_list(absent)}" if absent else ""))


def select(nodes, target):
    """'all', a node id, a namespace name, or a range like 0-7."""
    if target == "all":
        return nodes
    by_id = {n["id"]: n for n in nodes}
    try:
        if "-" in target:
            a, b = (int(x) for x in target.split("-", 1))
            return [by_id[i] for i in range(a, b + 1)]
        i = int(target[1:]) if target.startswith("n") else int(target)
        return [by_id[i]]
    except (ValueError, KeyError):
        die(f"no such node or range: {target}")


def cmd_exec(args):
    need_root(PROG)
    st = load_active()
    if not args.cmd:
        die("give a command after --")
    launch.need()
    cluster = st["cluster"]
    picked = select(cluster["nodes"], args.target)
    if len(picked) == 1:
        sys.exit(launch.exit_code(subprocess.run(launch.argv(cluster, picked[0], args.cmd)).returncode))

    out_dir = runs_dir(Path(st["run_dir"]) / "exec" / time.strftime("%Y%m%d-%H%M%S"))

    def one(n):
        with open(out_dir / f"{n['ns']}.out", "w") as f:
            return n, launch.exit_code(subprocess.run(launch.argv(cluster, n, args.cmd),
                                                      stdout=f, stderr=subprocess.STDOUT).returncode)

    with ThreadPoolExecutor(max_workers=min(64, len(picked))) as ex:
        results = list(ex.map(one, picked))
    failed = [n["ns"] for n, rc in results if rc != 0]
    print(f"{len(picked)} nodes, {len(failed)} failed{': ' + ' '.join(failed[:20]) if failed else ''}; "
          f"output in {out_dir}")
    give_back(out_dir)
    if args.print:
        for n, _ in results:
            for line in (out_dir / f"{n['ns']}.out").read_text().splitlines():
                print(f"{n['ns']}: {line}")
    sys.exit(1 if failed else 0)


def main():
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    ref = "a TOML file (default: the reference config, emulator/harness.py tree32())"
    p = sub.add_parser("up", help="bring up the nodes described by a config")
    p.add_argument("config", nargs="?", help=ref)
    p.set_defaults(fn=cmd_up)
    p = sub.add_parser("check", help="check a config against the container's limits, change nothing")
    p.add_argument("config", nargs="?", help=ref)
    p.add_argument("--graph", action="store_true", help="also print the switches, fabric links, routes and nodes")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("cginit", help="delegate cgroup controllers to the nodes (once per container)")
    p.add_argument("--test", type=int, metavar="SECONDS",
                   help=f"undo again unless a new docker exec creates {CG_OK} within SECONDS")
    p.add_argument("--undo", action="store_true", help="put the container's cgroup back")
    p.set_defaults(fn=cmd_cginit)
    sub.add_parser("down", help="remove every node and switch").set_defaults(fn=cmd_down)
    sub.add_parser("status", help="what is up").set_defaults(fn=cmd_status)
    sub.add_parser("verify", help="check that the network up is its graph (emulator/verify.py)").set_defaults(
        fn=lambda args: sys.exit(verify.main()))
    p = sub.add_parser("exec", help="run a command in one node, a range or all: exec <target> [--print] -- <command>")
    p.add_argument("target", help="all, a node id, nN, or a range like 0-7")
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
