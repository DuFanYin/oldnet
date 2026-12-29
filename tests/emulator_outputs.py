"""tests/emulator_outputs.py <out dir>: the emulator's standard outputs, which a change that keeps its behaviour must
leave as they are, byte for byte (tests/check.sh's emu step compares them with a base): what it lays out for the
configs the code makes, on two made-up hosts; what it does to the kernel bringing some of them up and down (every ip
and tc batch, every write under /sys, the other commands, the burners' command lines, the state files) and taking a
bring-up that fails back down; each node's launch command line; the configs' TOML; a cut's lines; what its command
line prints; experiments.run's placement and plan files, and what it has the router do for a run's cuts; the noise
lines; and its own checks (emulator.validate), each whole: the configs it brings up, what it runs in the nodes and what
it says of their answers.

Needs no root and touches nothing of the system: the kernel is a recorder at the boundary of processes and files
(subprocess, and pathlib's paths under /sys/fs/cgroup, /sys/fs/resctrl, /sys/devices/system/cpu, runs/emulator-up,
build/ and the nodes' storages' directory, which go to a directory of its own), and what runs in the nodes is made up
(made_up_host.py). Nothing in the emulator's code is there for it. The emulator's names it calls are in one place below
(EMULATOR), so that the same program runs on the code before a rewrite and after it.
"""

import contextlib
import io
import itertools
import json
import shutil
import signal
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest import mock

from made_up_host import CG, HOSTS, KERNEL, ROOT, STORAGES, Kernel

sys.path.insert(0, str(ROOT))


# ---- the emulator's names this program calls


def EMULATOR():
    from common import record, signals
    from emulator import __main__ as cli_main
    from emulator import lifecycle
    from emulator.cluster import config, network
    from emulator.kernel import launch
    from emulator.measure import noise
    from emulator.validate import __main__ as checks_main
    from emulator.validate import scale

    return {
        "wan32": config.wan32,
        "nodes_config": config.nodes_config,
        "Nodes": config.Nodes,
        "Cpu": config.Cpu,
        "Emulation": config.Emulation,
        "dilation": config.DILATION,
        "pi5": lambda memory: {**config.PROFILES["pi5"], "cpu": 1, "memory": memory},
        "scale_config": scale.config,
        "to_toml": config.to_toml,
        "layout": lambda cfg: lifecycle.cluster_of(cfg, cfg.get("name")),  # config -> cluster, on this host's facts
        "refused": lifecycle.RefusedError,
        "up": lambda out, cfg, say: lifecycle.emulated(record.ExperimentRecord(out), cfg, log=say),
        "argv": launch.argv,
        "cut_lines": network.cut_lines,
        "main": cli_main.main,
        "select": cli_main.select,
        "noise_lines": noise.noise_lines,
        "held": signals.deferred_signals,
        "checks": {
            **{name: (checks_main.main, [name]) for name in checks_main.CHECKS},
            "scale": (scale.main, ["--nodes", "8", "40", "--idle", "1"]),
        },
        "records": record,  # the module whose ROOT is where the checks' records go (runs/)
    }


# ---- the configs the code makes


def configs(E):
    nc, nodes, cpu, emulation = (E[name] for name in ("nodes_config", "Nodes", "Cpu", "Emulation"))
    ccd0 = "0-7,32-39"
    out = {"wan32": E["wan32"](), "wan32-d1": E["wan32"](1), "wan32-d2": E["wan32"](2)}
    for mode in ("pin", "quota"):
        for k in (1, 2, 4, 8):
            name = f"cpu-{mode}-{k}"
            out[name] = nc(name, nodes(4 * k, {"cpu": 1 / k, "memory": "512M"}, "0-3"), cpu(mode))
    for placement, count in (("spread", 8), ("ccd", 8), ("ccd", 16)):
        out[f"place-{'pack' if placement == 'ccd' else placement}-{count}"] = nc(
            f"place-{placement}-{count}", nodes(count, {"cpu": 1, "memory": "512M"}, ccd0, placement)
        )
    for k in (1, 2, 4):
        for sl in ("0.3ms", "default", "4ms"):
            out[f"sched-{k}-{sl}"] = nc(
                f"sched-{k}-{sl.replace('.', 'p')}",
                nodes(8 * k, {"cpu": 1 / k, "memory": "512M"}, "0-7"),
                cpu(slice=sl),
            )
    for count, share in ((1, 1), (8, 1), (16, 1), (32, 0.5)):
        out[f"mem-{count}"] = nc(f"mem-{count}", nodes(count, {"cpu": share, "memory": "512M"}, ccd0, "spread"))
    capped = emulation(E["dilation"], rdt=True)
    out["resctrl30"] = nc("resctrl30", nodes(30, "pi5"), emulation=capped)
    out["burst"] = nc("burst", nodes(1, "pi5"), emulation=capped)
    for n in (128, 256, 512):
        out[f"idle{n}"] = E["scale_config"](n, mock.Mock(cpus=ccd0, memory="64M"))
    out["rpc8"] = nc("rpc8", nodes(8, E["pi5"]("12800M")), emulation=capped)
    out["rpc8-nodelay"] = nc(
        "rpc8-nodelay",
        nodes(8, E["pi5"]("12800M")),
        emulation=capped,
        network={"delay": "0ms", "jitter": "0ms"},
    )
    out["rpc15"] = nc("rpc15", nodes(15, E["pi5"]("7168M")), emulation=capped)
    out["rpc-single-pi"] = nc("rpc-single-pi", nodes(1, E["pi5"]("40G")), emulation=capped)
    out["rpc-single"] = nc("rpc-single", nodes(1, {"cpu": 16, "memory": "48G", "mem_bw": 55}, ccd0))
    out["quota-burnless"] = nc("quota", nodes(16, {"cpu": "1/2", "memory": "200M"}), cpu("quota"), emulation(4))
    out["quota-burnless"]["cpu"]["period"] = "20ms"
    whole = {"cpu": 1, "memory": "200M"}
    out["burn14"] = nc("burn14", nodes(14, whole, "1-7,33-39", "spread"), emulation=emulation(burn=True))
    out["lossy"] = nc(
        "lossy", nodes(4, whole), emulation=emulation(2), network={"loss": "1%", "burst": 4, "up": "10mbit"}
    )
    out["stored"] = nc(
        "stored",
        nodes(6, whole, "1-3,33-35", "spread"),
        emulation=emulation(burn=True),
        storage={"dir": str(STORAGES / "run"), "each": "8M"},
    )
    profiles = {
        "big": {"cpu": 2, "memory": "2G"},
        "half": {"cpu": 0.5, "memory": "512M"},
        "slow": {"cpu": 0.25, "memory": "200M"},
    }
    names = ["big", "half", "half", "slow", "half", "big", "slow"]
    out["mixed"] = nc("mixed", nodes(7, names, "0-7", profiles=profiles), emulation=emulation(2))
    profiles = {"half": {"cpu": 0.5, "memory": "512M"}, "slow": {"cpu": 0.0625, "memory": "200M"}}
    out["mixed-quota"] = nc("mixed-quota", nodes(3, ["half", "slow", "slow"], "0-1", profiles=profiles), cpu("quota"))
    return out


BAD = {
    "no-name": {"nodes": {"count": 1}},
    "bad-name": {"name": "Bad_Name", "nodes": {"count": 1}},
    "section": {"name": "x", "nodes": {"count": 1}, "racks": {}},
    "count": {"name": "x", "nodes": {"count": 0}},
    "profile": {"name": "x", "nodes": {"count": 1, "profile": "nope"}},
    "share": {"name": "x", "nodes": {"count": 1, "profile": "p"}, "profiles": {"p": {"cpu": 0.4, "memory": "1G"}}},
    "outside": {"name": "x", "nodes": {"count": 1, "cpus": "60-63"}},
    "too-many": {
        "name": "x",
        "nodes": {"count": 40, "profile": "q", "cpus": "0-7"},
        "profiles": {"q": {"cpu": 0.25, "memory": "200M"}},
    },
    "memory": {"name": "x", "nodes": {"count": 2, "profile": "p"}, "profiles": {"p": {"cpu": 1, "memory": "100G"}}},
    "placement": {"name": "x", "nodes": {"count": 1, "placement": "row"}},
    "mode": {"name": "x", "nodes": {"count": 1}, "cpu": {"mode": "share"}},
    "slice": {"name": "x", "nodes": {"count": 1}, "cpu": {"slice": "1s"}},
    "impl": {"name": "x", "nodes": {"count": 1}, "network": {"impl": "tbf"}},
    "net-key": {"name": "x", "nodes": {"count": 1}, "network": {"latency": "1ms"}},
    "net-rate": {"name": "x", "nodes": {"count": 1}, "network": {"up": "fast"}},
    "net-loss": {"name": "x", "nodes": {"count": 1}, "network": {"loss": "100%"}},
    "net-burst": {"name": "x", "nodes": {"count": 1}, "network": {"burst": 0}},
    "emu-key": {"name": "x", "nodes": {"count": 1}, "emulation": {"warp": 1}},
    "dilation": {"name": "x", "nodes": {"count": 1}, "emulation": {"dilation": 0.5}},
    "rdt-quota": {"name": "x", "nodes": {"count": 1}, "cpu": {"mode": "quota"}, "emulation": {"rdt": True}},
    "burn-quota": {"name": "x", "nodes": {"count": 1}, "cpu": {"mode": "quota"}, "emulation": {"burn": True}},
    "l3": {"name": "x", "nodes": {"count": 1}, "emulation": {"l3_ways": 17}},
    "rdt-slots": {
        "name": "x",
        "nodes": {"count": 32, "profile": "q", "cpus": "0-7,32-39", "placement": "spread"},
        "profiles": {"q": {"cpu": 0.25, "memory": "200M", "mem_bw": 0.5}},
        "emulation": {"rdt": True},
    },
    "profiles-count": {"name": "x", "nodes": {"count": 3, "profile": ["pi5", "pi5"]}},
    "profiles-room": {
        "name": "x",
        "nodes": {"count": 3, "profile": ["p", "q", "p"], "cpus": "0-1"},
        "profiles": {"p": {"cpu": 0.5, "memory": "1G"}, "q": {"cpu": 1, "memory": "1G"}},
    },
    "rdt-unlike": {
        "name": "x",
        "nodes": {"count": 2, "profile": ["p", "q"], "cpus": "0-1"},
        "emulation": {"rdt": True},
        "profiles": {"p": {"cpu": 0.5, "mem_bw": 1}, "q": {"cpu": 0.5, "mem_bw": 2}},
    },
    "device": {"name": "x", "nodes": {"count": 1, "profile": "p"}, "profiles": {"p": {"cpu": 1, "device": "vax"}}},
}


def dump(x):
    return json.dumps(x, indent=1, sort_keys=True, default=str) + "\n"


def layouts(E, out):
    """every config on each host: its cluster (or why it is refused), each node's launch command line, its TOML"""
    cfgs = configs(E)
    for name, cfg in cfgs.items():
        (out / "toml").mkdir(parents=True, exist_ok=True)
        (out / "toml" / f"{name}.toml").write_text(E["to_toml"](cfg))
    for host in HOSTS:
        d = out / "layouts" / host
        d.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            k = Kernel(tmp, host)
            with k.patched():
                for name, cfg in {**cfgs, **{f"bad-{n}": c for n, c in BAD.items()}}.items():
                    try:
                        cluster = E["layout"](cfg)
                    except E["refused"] as e:
                        (d / f"{name}.refused").write_text(k.text(str(e)) + "\n")
                        continue
                    (d / f"{name}.json").write_text(dump(asdict(cluster)))
                    (d / f"{name}.argv").write_text(
                        "".join(
                            k.text(" ".join(E["argv"](cluster, n, ["prog", "-x", 1]))) + "\n" for n in cluster.nodes
                        )
                    )


def in_order(lines):
    """the lines of a bring-up in their order, and its teardown's sorted: it walks the cgroups in the order the
    kernel lists them, which is no order"""
    i = lines.index("== down") if "== down" in lines else len(lines)
    return "".join(x + "\n" for x in lines[: i + 1] + sorted(lines[i + 1 :]))


def updown(E, out):
    """bring a few configs up and down on the ccd0 host: what was done to the kernel, in order where it is in order
    (each namespace's batches are run side by side: each apart), the state files; and a bring-up whose ip batch in
    n3 fails, taken down again"""
    cfgs = configs(E)
    for name, fail in (
        ("wan32", None),
        ("resctrl30", None),
        ("cpu-quota-2", None),
        ("burn14", None),
        ("lossy", None),
        ("stored", None),
        ("wan32", "n3"),
    ):
        d = out / "updown" / (name + (f"-fails-in-{fail}" if fail else ""))
        d.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            k = Kernel(tmp, "ccd0")
            k.fail_netns = fail
            said = []
            rec = Path(tmp) / "record"
            rec.mkdir()
            states = {}
            with k.patched():
                try:
                    with E["up"](rec, cfgs[name], said.append):
                        for f in ("state.json", "hosts.tsv"):
                            states[f] = next(k.roots[ROOT / "runs" / "emulator-up"].rglob(f)).read_text()
                        states["active.json"] = (k.roots[ROOT / "runs" / "emulator-up"] / "active.json").read_text()
                        states["record"] = "".join(f"{p.name}\n{p.read_text()}" for p in sorted(rec.iterdir()))
                        k.sys.append("== down")
                        k.calls.append("== down")
                except RuntimeError as e:
                    said.append(f"raised {type(e).__name__}: {e}")
            for (tool, ns), texts in sorted(k.batches.items()):
                if fail and ns != "(host)":  # which namespaces' batches ran before the failing one is the pool's
                    continue
                (d / f"{ns}.{tool}").write_text(k.text("".join(t + "--\n" for t in texts)))
            (d / "sys.txt").write_text(k.text(in_order(k.sys)))
            (d / "calls.txt").write_text(k.text(in_order(k.calls)))
            (d / "said.txt").write_text(k.text("".join(x + "\n" for x in said)))
            left = sorted(str(k.unmap(p)) for r in KERNEL for p in k.roots[r].rglob("*") if p.is_dir())
            state = sorted(p.name for p in k.roots[ROOT / "runs" / "emulator-up"].rglob("*"))
            (d / "left.txt").write_text(
                k.text("".join(x + "\n" for x in left)) + f"namespaces {sorted(k.ns)}\nstate {state}\n"
            )
            for f, text in states.items():
                if f.endswith(".json"):
                    st = json.loads(text)
                    for key in ("started", "timing_s"):
                        st.pop(key, None)
                    text = dump(st)
                (d / f).write_text(k.text(text))


def cuts(E, out):
    """the lines that begin and end a cut, in the router's namespace: two sides, one way, and two cuts at once"""
    with tempfile.TemporaryDirectory() as tmp:
        k = Kernel(tmp, "ccd0")
        with k.patched():
            cluster = E["layout"](configs(E)["wan32"])
    text = []
    for no, a, b, oneway in (
        (0, [0, 1], [2, 3], False),
        (1, [5], [6, 7, 8], True),
        (2, [0], list(range(1, 32)), False),
    ):
        begin, end = E["cut_lines"](cluster, no, a, b, oneway)
        text += [f"== cut {no}: {a} {'to' if oneway else 'from'} {b}", *begin, "-- ends", *end]
    (out / "cuts.txt").write_text("\n".join(text) + "\n")


def command_line(E, out):
    """what `check` prints for configs, `status` for a cluster up and for none, and the nodes `exec` picks"""
    d = out / "cli"
    d.mkdir()
    cfgs = configs(E)
    with tempfile.TemporaryDirectory() as tmp:
        k = Kernel(tmp, "ccd0")
        files = {}
        for name in ("resctrl30", "burn14", "lossy", "mixed"):
            files[name] = Path(tmp) / f"{name}.toml"
            files[name].write_text(E["to_toml"](cfgs[name]))
        runs = [("check", []), ("check-graph", ["--graph"])] + [(f"check-{n}", [str(p)]) for n, p in files.items()]
        with k.patched():
            for tag, args in runs + [("status-none", None)]:
                buf = io.StringIO()
                argv = ["emulator", "status"] if args is None else ["emulator", "check", *args]
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
                    try:
                        E["main"]()
                    except SystemExit as e:
                        buf.write(f"exit {e.code}\n")
                (d / f"{tag}.txt").write_text(k.text(buf.getvalue()))
            cluster = E["layout"](cfgs["burn14"])
            state = {
                "config": "x.toml",
                "run_dir": "runs/emulator-up/burn14",
                "started": "2026-12-21 00:00:00",
                "timing_s": {},
                "cluster": asdict(cluster),
            }
            (k.roots[ROOT / "runs" / "emulator-up"] / "active.json").write_text(json.dumps(state))
            k.ns = {n.ns for n in cluster.nodes[:-2]} | {"wan"}
            for c in cluster.burn[:-1]:
                (k.roots[CG] / "nodes" / f"burn{c}").mkdir()
                (k.roots[CG] / "nodes" / f"burn{c}" / "cgroup.procs").write_text("" if c == 1 else "77\n")
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", ["emulator", "status"]), contextlib.redirect_stdout(buf):
                E["main"]()
            (d / "status-up.txt").write_text(k.text(buf.getvalue()))
            lines = []
            for target in ("all", "3", "n3", "0-7", "12-13", "x", "99"):
                try:
                    lines.append(f"{target}: {[n.ns for n in E['select'](cluster.nodes, target)]}")
                except SystemExit as e:
                    lines.append(f"{target}: exit {e.code}")
            (d / "select.txt").write_text("\n".join(lines) + "\n")


def layout(stages, shards_per_stage, *more):
    return ["--stages", str(stages), "--shards-per-stage", str(shards_per_stage), *more]


def experiments_run(E, out):
    """experiments.run's emulated nodes, where its processes go and the plan it writes, for a few runs"""
    from common.ranges import parse_list
    from emulator.host.facts import ccd_and_core_of
    from experiments.run import options
    from experiments.run.device import cpu_lines
    from experiments.run.host import NodeCpus
    from experiments.run.launchers import HostShare, emulated_places
    from experiments.run.plan_file import nominal_memory, plan_lines, write_plan

    d = out / "run"
    d.mkdir()
    duo = ["--emulate", "duo256m"]
    runs = {
        "spread": [*duo, *layout(2, 2, "--replication", "2"), "--cpus", "1-7"],
        "interleave241": [*duo, *layout(14, 16, "--nodes", "240"), "--cpus", "1-7"],
        "interleave1124": [*duo, *layout(20, 16, "--nodes", "1120"), "--cpus", "1-7,9-23,33-39"],
        "lossy": [
            *duo,
            *layout(4, 2, "--replication", "2"),
            "--loss",
            "1%",
            "--burst",
            "4",
            "--dilation",
            "2",
            "--cpus",
            "1-7",
        ],
        "no-core": [*duo, *layout(14, 16, "--nodes", "240"), "--no-core"],
        "node-mem": [*duo, *layout(14, 16, "--nodes", "240"), "--node-mem", "180"],
        "host": ["--emulate", "host", *layout(4, 2, "--replication", "2")],
        "kinds": [
            *duo,
            *layout(2, 2, "--replication", "2"),
            "--cpus",
            "1-7",
            "--kind",
            "old:3,5-6:slow=2,storage-mbs=10",
            "--kind",
            "small:1:mem-mb=150.5",
        ],
        "local": layout(2, 2, "--replication", "2"),
    }
    with tempfile.TemporaryDirectory() as tmp:
        k = Kernel(tmp, "all")
        with k.patched():
            for name, args in runs.items():
                o = options.parse(args)
                if o.emulate and o.cpus:
                    share = HostShare(NodeCpus(o.cpus, "given"), nominal_memory(o), 8, 0)
                    places = emulated_places(o, share, ccd_and_core_of(parse_list(o.cpus)), Path("/run/run"))
                    cfg = {k: v for k, v in places.config.items() if k != "storage"}
                    (d / f"{name}.toml").write_text(E["to_toml"](cfg))
                    cluster = E["layout"](cfg)
                    (d / f"{name}.json").write_text(dump(asdict(cluster)))
                    text = [f"most on a thread {places.max_per_thread}"]
                    text += [f"process {p} node {p} thread {x.cpus}" for p, x in enumerate(cluster.nodes[: o.N])]
                    text += [
                        f"probe end {k} node {p} thread {cluster.nodes[p].cpus}" for k, p in enumerate(places.probes)
                    ]
                    (d / f"{name}.placed").write_text("\n".join(text) + "\n")
                at = mock.Mock(
                    pad=cpu_lines(o.device) if o.emulate else [],
                    device=o.device,
                    ip=lambda i: f"10.1.{i // 128}.{2 * (i % 128) + 1}",
                )
                pd = Path(tmp) / name
                pd.mkdir()
                plan = write_plan(plan_lines(o, pd, nominal_memory(o), places=at), pd / "plan.txt")
                (d / f"{name}.plan").write_text(k.text((pd / plan.name).read_text()))


def run_cuts(E, out):
    """what a run's cuts have the router do (experiments.run: --fault cut and oneway, begun and healed), each batch"""
    from experiments.run import faults
    from experiments.run.launchers import EmulatedLauncher

    events, cuts = faults.parse(["cut:1,5@2-12", "oneway:0-1|3,r@3-4", "cut:r|2@5"], 8, 1)
    with tempfile.TemporaryDirectory() as tmp:
        k = Kernel(tmp, "ccd0")
        with k.patched():
            launcher = EmulatedLauncher(mock.Mock(cluster=E["layout"](configs(E)["wan32"])), {}, [], [])
            for _, what, which in events:
                launcher.cut(which, cuts[which], what != "heal")
        (out / "run" / "cuts.txt").write_text("".join(t + "--\n" for t in k.batches[("ip", "wan")]))


def own_checks(E, out):
    """each of the emulator's own checks as its command runs it, on a quiet host whose programs answer at once: what it
    prints and leaves as its summary, the configs it brings up, the commands it runs (a teardown's unmounts sorted: they
    run side by side), and what the router was given"""
    for name, (main, args) in E["checks"].items():
        d = out / "validate" / name
        d.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            k = Kernel(tmp, "ccd0")
            repo, said = Path(tmp) / "repo", io.StringIO()
            repo.mkdir()
            handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
            with (
                k.patched(),
                k.clock.patched(),
                mock.patch.object(E["records"], "ROOT", repo),
                mock.patch.object(sys, "argv", ["check", *args]),
                contextlib.redirect_stdout(said),
            ):
                try:
                    rc = main()
                except RuntimeError as e:
                    rc = f"{type(e).__name__}: {e}"
            for s, h in handlers.items():  # a check ends on a signal: this program as before
                signal.signal(s, h)
            left = next(p.parent for p in repo.rglob("summary.json"))
            calls = [
                x
                for unmount, xs in itertools.groupby(k.calls, lambda x: x.startswith("umount "))
                for x in (sorted(xs) if unmount else xs)
            ]
            for f, text in (
                ("said.txt", said.getvalue() + f"ends with {rc}\n"),
                ("summary.json", (left / "summary.json").read_text() + "\n"),
                ("configs.toml", "".join(p.read_text() + "\n" for p in sorted(left.glob("*.toml")))),
                ("calls.txt", "\n".join(calls) + "\n"),
                (
                    "router.txt",
                    "".join(t + "--\n" for t in k.batches[("ip", "wan")] if "-force" not in t and " table " in t),
                ),
            ):
                if text:
                    (d / f).write_text(k.text(text))


def noise(E, out):
    rec = [
        {
            "tag": "a",
            "other_cpu": 0.02,
            "threads": [
                {
                    "cpu": 1,
                    "busy": 0.9,
                    "nodes": 0.8,
                    "burn": 0.05,
                    "others": 0.05,
                    "sibling": 33,
                    "sibling_nodes": False,
                    "sibling_busy": 0.3,
                },
                {
                    "cpu": 2,
                    "busy": 0.5,
                    "nodes": 0.45,
                    "burn": 0.0,
                    "others": 0.05,
                    "sibling": 34,
                    "sibling_nodes": True,
                    "sibling_busy": 0.9,
                },
            ],
        },
        {"tag": "b", "other_cpu": 0.2, "threads": []},
    ]
    (out / "noise.txt").write_text("\n".join(E["noise_lines"](rec)) + "\n")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: tests/emulator_outputs.py <out dir>")
    out = Path(sys.argv[1])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    E = EMULATOR()
    for step in (layouts, updown, cuts, command_line, experiments_run, run_cuts, noise, own_checks):
        step(E, out)
    print(f"{sum(1 for p in out.rglob('*') if p.is_file())} files in {out}")


if __name__ == "__main__":
    main()
