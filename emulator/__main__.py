"""The emulator's command line: bring up and drive a set of emulated small nodes.

Run inside the container as root, from the repository's root:
  docker exec -u root oldnet uv run -m emulator cginit --test 30   # once per container: delegate cgroup controllers
  docker exec -u root oldnet uv run -m emulator check --graph   # what the reference config would make
  docker exec -u root oldnet uv run -m emulator up              # or up <config.toml>
  docker exec -u root oldnet uv run -m emulator status
  docker exec -u root oldnet uv run -m emulator exec 3 -- ping -c 3 10.1.0.3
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

from common.record import give_back, runs_dir
from emulator import ACTIVE, CG_OK, STATE, cgroup, launch, lifecycle, need_root, netns, network, verify
from emulator import config as configmod
from emulator.host import fmt_list

PROG = "emulator"


def die(msg):
    sys.exit(f"{PROG}: {msg}")


def load_active():
    if not ACTIVE.exists():
        die(f"nothing is up (no {ACTIVE})")
    return json.loads(ACTIVE.read_text())


def load_cluster(path):
    """the cluster of the config at path, or without one of the reference config (emulator/config.py, wan32())"""
    try:
        if path:
            return lifecycle.layout(lifecycle.read_config(path), path)
        cfg = configmod.wan32()
        return lifecycle.layout(cfg, cfg["name"])
    except lifecycle.RefusedError as e:
        die(str(e))


def config_of(path):
    """the config at path, or the reference config, recorded under runs/emulator-up/ to bring up: (config, path)"""
    if path:
        return lifecycle.read_config(path), path
    cfg = configmod.wan32()
    out = runs_dir(STATE) / f"{cfg['name']}.toml"
    out.write_text(configmod.to_toml(cfg))
    give_back(out)
    return cfg, out


def describe(link):
    """a node's link in a few words"""
    loss = "no loss" if float(link["loss"][:-1]) == 0 else f"loss {link['loss']}" + (
        f" in runs of {link['burst']:g}" if link["burst"] > 1 else "")
    return (f"{link['up']} up, {link['down']} down, {link['delay']} one way, jitter {link['jitter']} on average, "
            f"{loss}")


def print_graph(t):
    for ln in t["links"]:
        a, b = ln["ends"]
        print(f"node {a['ns']}: {a['ip']}/{t['prefixlen']} on {a['dev']}, to {b['ns']}/{b['dev']} {b['ip']}")


def cpu_share(profile):
    """a node's CPU as the profile gives it: its share, or the CPUs the config gives each node"""
    return "CPUs given each node" if profile["cpu"] is None else f"{profile['cpu']:g} CPU"


def nodes_of(t):
    """[(a profile of the cluster's, which nodes are of it in words: nothing when all are)]"""
    of = configmod.profiles_of(t)
    return [(p, f", nodes {fmt_list(ids)}" if len(of) > 1 else "") for p, ids in of]


def cmd_check(args):
    t = load_cluster(args.config)
    c = t["cpu"]
    profiles = ", ".join(f"profile {p['name']} ({cpu_share(p)}, {p['memory'] >> 20} MiB{which})"
                         for p, which in nodes_of(t))
    print(f"{t['name']}: ok: {len(t['nodes'])} nodes on a WAN, {profiles}, "
          f"cpu {c['mode']}/{c['placement']} on {c['cpus']}, "
          f"slice {c['slice_us'] or 'default'} us, dilation {t['dilation']:g}")
    if t.get("rdt"):
        g = t["rdt"]["groups"]
        caps = sorted({v["gbs"] for x in g for v in x["ccds"].values()})
        print(f"rdt: {len(g)} resctrl groups, memory bandwidth {', '.join(f'{c:g}' for c in caps)} GB/s per running "
              f"node, L3 2 MB per group")
    if t.get("burn"):
        print(f"burn: a burner on each of the nodes' {len(t['burn'])} CPUs ({fmt_list(t['burn'])}), in nodes/burn<cpu>")
    dil = (f"; tc shapes them as {t['shaping']} (time dilation {t['dilation']:g})"
           if t["dilation"] != 1 else "")
    print(f"each node's link: {describe(t['link'])}{dil}")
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
        cfg, path = config_of(args.config)
        lifecycle.up(lifecycle.layout(cfg, path), path)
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
    want = [n["ns"] for n in t["nodes"]] + [network.WAN]
    have = set(names)
    missing = [x for x in want if x not in have]
    print(f"{t['name']}: {len(t['nodes'])} nodes on a WAN, up since {st['started']}")
    for p, which in nodes_of(t):
        print(f"profile {p['name']}: {cpu_share(p)}, {p['memory'] >> 20} MiB{which}; ", end="")
    print(f"cpu {t['cpu']['mode']}/{t['cpu']['placement']} on {t['cpu']['cpus']}")
    print(f"each node's link: {describe(t['link'])}" +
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
    ref = "a TOML file (default: the reference config, emulator/config.py wan32())"
    p = sub.add_parser("up", help="bring up the nodes described by a config")
    p.add_argument("config", nargs="?", help=ref)
    p.set_defaults(fn=cmd_up)
    p = sub.add_parser("check", help="check a config against the container's limits, change nothing")
    p.add_argument("config", nargs="?", help=ref)
    p.add_argument("--graph", action="store_true", help="also print every node's address and link")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("cginit", help="delegate cgroup controllers to the nodes (once per container)")
    p.add_argument("--test", type=int, metavar="SECONDS",
                   help=f"undo again unless a new docker exec creates {CG_OK} within SECONDS")
    p.add_argument("--undo", action="store_true", help="put the container's cgroup back")
    p.set_defaults(fn=cmd_cginit)
    sub.add_parser("down", help="remove every node and the router").set_defaults(fn=cmd_down)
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
