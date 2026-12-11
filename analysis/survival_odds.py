"""Survival of the model on many small nodes, the math only, no experiment (docs/protocol.md).
Writes docs/figures/survival_odds.svg and prints the tables.

  docker exec oldnet uv run --group plots -m analysis.survival_odds --fit runs/old/scale/fit-20261208-0721.txt

The model is cut into S positions (a stage's rank: S = G x P nodes' worth of shards, the fewest
that fit the device, the design notes) and N = S x r nodes hold them, one shard each: every
position has r hot replicas, one of which sends (its primary). Shards come from:
  A: memory alone: a position whose replicas all die is gone, and with it the model;
  B: every device's storage holding the whole model: any node can load any shard, so the model
     lives while N alive >= S, whatever was killed; losing a position's last replica is a pause (the
     shard read from storage, the request's state rebuilt), not the end;
  C (the one used, 12-08): every device's storage holding its own shard and c - 1 others (c = 4, 5):
     r c nodes can load a position; a node gone, its c shards are fetched over the network by others
     to keep that many. Killed faster than that, C dies when a position loses all r c; slower, it
     lives to the end B does (N alive >= S) once c >= 2. A is C with c = 1, B the most it can be.
A request's state on a dead primary is kept by one of:
  re-prefill: nothing kept; the whole context computed again, from layer 0 (or from the lost stage,
              its input of every past token logged to storage: "partial");
  sync:       the primary sends its replicas what changes each token: the whole DeltaNet state of its
              shard ("sync full"), or only the inputs of the update, the replicas applying it ("sync
              replay"; the conv column, g and beta), and K and V of the attention layers;
  shadow:     the replicas compute the same layers at the same time, on the same parts (the
              multicast reaches them too), and send nothing until they become primary.
Times are emulated devices' (emulator/devices.py), token times from the math model (analysis.speed_model,
fitted on the runs listed).
"""
import argparse
import math

import matplotlib.pyplot as plt

from analysis import figures as fg
from analysis import layouts as layoutmod
from analysis import speed_model as md
from emulator.devices import DEVICES
from experiments import MODEL, ROOT

N_MAX = 1024
LEAF = 32                       # nodes per access switch
DEVICES3 = ("pi4", "zero2w", "duo256m")
NAMES = {"pi4": "Pi 4 (1 GB)", "zero2w": "Pi Zero 2 W", "duo256m": "Duo 256M (A53)"}
POSITIONS = {"pi4": (32, 64, 128, 256, 512), "zero2w": (128, 256, 512), "duo256m": (256, 512)}
DETECT = 0.5                    # s: a dead node noticed (heartbeats every 0.1 s, a few missed) and the next replica
                                # sending: an assumption, the same for every device
SD_RATE = 20e6                  # B/s: a shard read from a device's microSD (sequential; 20-45 MB/s on these boards)
CHUNK = 512                     # tokens per prefill chunk (the engine's)
# prefill: one host thread's time per token and layer, from emu15-bytes-h2-long-20261207-171251 (15 nodes,
# 3-4 layers each, host CPU): 16.4 ms per token more for each token more of prompt (1879 -> 7352 -> 13149
# tokens: 86, 178, 273 s wall), over the 4 layers of the slowest node; a device takes its graph-op ratio
# (emulator/devices.py) times that. If a 3-layer node was the slowest it is 5.5 ms: re-prefill is if anything
# slower than computed here.
PF_LAYER = 16.4e-3 / 4
# Gated DeltaNet (the GGUF: ssm.state_size 128, time_step_rank 32, group_count 16, inner_size 4096, conv_kernel 4)
SSM_S, SSM_V, SSM_K, SSM_INNER = 128, 32, 16, 4096
STATE = SSM_S * SSM_S * SSM_V * 4               # a layer's recurrent state, f32 (2 MiB)
CONV_CH = 2 * SSM_K * SSM_S + SSM_INNER         # channels through the conv (q, k, v): 8192
STEP_IN = CONV_CH * 4 + 2 * SSM_V * 4           # what one token's update takes: the conv input column, g, beta
CTXS = (512, 2048, 8192)
MTTF_H = (24, 24 * 7)           # each node failing on average once a day, once a week (it comes back later)
F_GRID = [i / 200 for i in range(0, 200)]
STORE = (4, 5)                  # C: shards a device stores (its own and 3 or 4 more; 12-08)


# ---------------------------------------------------------------- layouts and times

def layouts(cur):
    """per device and position count S: (G, P, ranges, ms per token, MiB per node) of the fastest split
    layout that fits a node's memory (the math model, access switches of LEAF)"""
    out = {}
    for dev in DEVICES3:
        x, lay = md.device_layouts(cur, dev, LEAF)
        out[dev] = {"model": x}
        for S in POSITIONS[dev]:
            fit = [r for r in lay[S] if r[3] and r[4]]
            if not fit:
                continue
            P, t, mib, _, _ = min(fit, key=lambda r: r[1])
            ranges, _ = layoutmod.split_layout(x.c, S, P)
            out[dev][S] = {"G": S // P, "P": P, "ranges": ranges, "ms": t, "mib": mib}
    return out


def state_bytes(c, ranges, P):
    """per token, on the busiest node: (whole DeltaNet state change + conv column, update inputs) of its
    shard, plus its K and V (both ways the same)"""
    full = replay = 0
    for a, b in ranges:
        f = r = kv = 0
        for il in range(a, b + 1):
            if c["cache"][il] == 0:             # DeltaNet: no cache growing with the context
                f += (STATE + CONV_CH * 4) / P
                r += STEP_IN / P
            else:
                kv += c["cache"][il] / min(P, layoutmod.KV_HEADS)
        full, replay = max(full, f + kv), max(replay, r + kv)
    return full, replay


def prefill_stage(x, dev, lay):
    """s per token for the slowest stage in prefill: its share of the layers' CPU, two all-reduces per
    layer of P - 1 partial sums each (all ready at once: every partial sum through the downlink), the pass on"""
    P, rate = lay["P"], x.rate
    nl = max(b - a + 1 for a, b in lay["ranges"])
    return (nl * PF_LAYER * DEVICES[dev].cpu[0] / P + nl * 2 * (P - 1) * x.M_VEC / rate + x.HIDDEN / rate)


def reprefill(x, dev, lay, ctx):
    """(whole model again with CHUNK-token chunks in a pipeline of G stages, the lost stage alone from
    its logged inputs) in s"""
    st = prefill_stage(x, dev, lay)
    chunk = min(CHUNK, ctx)
    return (math.ceil(ctx / CHUNK) + lay["G"] - 1) * chunk * st, ctx * st


def reload_s(lay):
    """a shard read from storage (B), s"""
    return (lay["mib"] - md.FIXED_MIB) * md.MIB / SD_RATE


# ---------------------------------------------------------------- probabilities

def binom_tail(n, p, k):
    """P(Binomial(n, p) >= k)"""
    if k <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
             for i in range(k, n + 1)]
    m = max(terms)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in terms))


def p_replicas(f, S, r):
    """every position keeps a replica when each node dies with probability f, independently: A alive; B
    without a pause for a shard read from storage"""
    return (1 - f ** r) ** S


def p_nodes(f, N, S):
    """B alive: at least S of N nodes left"""
    return binom_tail(N, 1 - f, S)


def p_store(f, S, r, c, N):
    """C alive when each node dies with probability f: every position keeps one of its r c nodes that
    store it, and at least S nodes are left"""
    return (1 - f ** (r * c)) ** S * p_nodes(f, N, S)


def p_switches(f, S, r, W, aligned):
    """every position keeps a replica when each access switch dies with probability f (all its nodes),
    a position's r replicas on r different switches: aligned, the switches in W / r fixed sets of r
    (replica k of a block of positions on switch k of its set); else each position on its own r"""
    sets = W // r if aligned else S
    return (1 - f ** r) ** sets


def attrition(N, S, c=1):
    """nodes killed one at a time at random, slower than shards are moved (each kill followed by the
    survivors spreading the positions evenly again: in memory, and with C on storage, c shards a
    node): the probability to have died by k kills (on killing the last node storing a position:
    A, c = 1, its last replica), and over the whole run down to S nodes the expected primaries killed
    and last replicas in memory killed (B and C: shards read from storage)"""
    alive, dead_by = 1.0, []
    prim = last = 0.0
    for k in range(N - S + 1):
        n = N - k                               # nodes alive before kill k + 1
        lone = max(0, 2 * S - n * c)            # positions stored on one node only
        dead_by.append(1 - alive)
        if n > S:
            prim += S / n
            last += max(0, 2 * S - n) / n
        alive *= 1 - min(1.0, lone / n)
    return dead_by, prim, last


# ---------------------------------------------------------------- report

def main(fit_list):
    dense, exp, head = md.layer_bytes()
    m = md.Model(dense, exp, head, md.fit(dense, exp, head))
    c = layoutmod.costs(MODEL)
    cur = md.Current(m, c, md.read_runs(fit_list))
    L = layouts(cur)
    res = {}
    print(f"assumptions: detection {DETECT} s, storage {SD_RATE / 1e6:g} MB/s, prefill {PF_LAYER * 1e3:.1f} ms per "
          f"token and layer on a host thread (x the device's graph-op ratio), access switches of {LEAF}\n")

    print("1. Layouts with N = 1024 nodes: S positions x r replicas (the fastest split layout that fits S nodes)")
    for dev in DEVICES3:
        for S in POSITIONS[dev]:
            if S not in L[dev]:
                continue
            lay = L[dev][S]
            r = N_MAX // S
            print(f"  {dev:8} S {S:4} = {lay['G']:2} x {lay['P']:2}, r {r:2}: {lay['ms']:6.0f} ms/token "
                  f"({1e3 / lay['ms']:.3f} tok/s), {lay['mib']:4.0f} MiB per node; B survives losing "
                  f"{100 * (1 - S / N_MAX):.0f}% of nodes; primaries die {S}/MTTF per hour")
    print("  -> fewer positions are as fast or faster, lose more nodes before the end and pause less often: "
          "S = the fastest that fits (the fewest, but for the Pi 4's 32, as fast as 64 with 869 of 900 MiB), "
          "r = 1024 / S\n")

    best = {dev: min((S for S in POSITIONS[dev] if S in L[dev]), key=lambda S: L[dev][S]["ms"]) for dev in DEVICES3}

    print("2. Nodes killed at once, each with probability f (no time to move shards)")
    print("   A alive / B, C without a shard read = (1 - f^r)^S; C alive = (1 - f^(r c))^S P(alive nodes >= S); "
          "B alive = P(alive nodes >= S); 512 x 1: no replicas")
    fs = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
    print("   " + " " * 30 + "  ".join(f"f={f:<5g}" for f in fs))
    for dev in DEVICES3:
        S = best[dev]
        r = N_MAX // S
        print(f"   {dev:8} {S:4} x {r:2}  A        " + "  ".join(f"{p_replicas(f, S, r):7.3f}" for f in fs))
        for cc in STORE:
            print(f"   {'':8} {'':9}  C, c = {cc}" + "  ".join(f"{p_store(f, S, r, cc, N_MAX):7.3f}" for f in fs))
        print(f"   {'':8} {'':9}  B        " + "  ".join(f"{p_nodes(f, N_MAX, S):7.3f}" for f in fs))
    print(f"   {'any':8}  512 x  1  A = B    " + "  ".join(f"{p_replicas(f, 512, 1):7.3f}" for f in fs))
    print("   whole access switches killed, each with probability f (32 switches): every position keeps a replica")
    for dev in DEVICES3:
        S = best[dev]
        r = N_MAX // S
        W = N_MAX // LEAF
        print(f"   {dev:8} replicas on aligned switch sets  "
              + "  ".join(f"{p_switches(f, S, r, W, True):7.3f}" for f in fs))
        print(f"   {'':8} each position its own switches  "
              + "  ".join(f"{p_switches(f, S, r, W, False):7.3f}" for f in fs))
    print("   targeted (the killer knows who holds what), killing faster than shards are fetched back: A dies "
          "after the r nodes of one position, C after its r c (" + ", ".join(
              f"{dev} {N_MAX // best[dev]} / {N_MAX // best[dev] * STORE[0]}-{N_MAX // best[dev] * STORE[-1]}"
              for dev in DEVICES3) + "), B only after N - S + 1\n")

    print("3. Killed one at a time (slower than shards move), down to the end")
    for dev in DEVICES3:
        S = best[dev]
        dead_by, prim, last = attrition(N_MAX, S)
        q = {p: next((k for k, d in enumerate(dead_by) if d >= p), None) for p in (0.05, 0.5, 0.95)}
        pct = {p: f"{100 * k / N_MAX:.0f}%" if k is not None else "-" for p, k in q.items()}
        cs = []
        for cc in STORE:
            d2, _, _ = attrition(N_MAX, S, cc)
            k2 = next((k for k, d in enumerate(d2) if d >= 0.5), None)
            cs.append(f"C (c = {cc}) " + (f"half dead after {100 * k2 / N_MAX:.0f}%" if k2 is not None else
                                          "alive as long as B"))
        lay = L[dev][S]
        rep_s = STORE[0] * (lay["mib"] - md.FIXED_MIB) * md.MIB / L[dev]["model"].rate
        print(f"   {dev:8} {S} x {N_MAX // S}: A dead (5/50/95%) after {pct[0.05]} / {pct[0.5]} / {pct[0.95]} of nodes "
              f"killed; {', '.join(cs)}; B after {100 * (N_MAX - S + 1) / N_MAX:.1f}%; on the way {prim:.0f} "
              f"primaries killed, B and C read {last:.0f} shards from storage; C fetches {STORE[0]} shards back per "
              f"node killed: {rep_s:.0f} s of one link")
        res.setdefault(dev, {})["dead_by"] = dead_by
        res[dev]["dead_by_c"] = attrition(N_MAX, S, STORE[0])[0]
    print()

    print("4. Pause when a primary dies (s): detection + what the method needs; last replica (B): + shard read "
          "+ re-prefill")
    print(f"   {'':8} {'':5} {'shadow':>7} {'sync':>7}  "
          + "  ".join(f"re-prefill ctx {ctx:<5} (partial)" for ctx in CTXS)
          + "   last replica, ctx 2048")
    for dev in DEVICES3:
        S = best[dev]
        x, lay = L[dev]["model"], L[dev][S]
        tok = lay["ms"] / 1e3
        rp = {ctx: reprefill(x, dev, lay, ctx) for ctx in CTXS}
        sync = DETECT + tok                     # the token in flight computed again from the lost stage
        cells = "  ".join(f"{DETECT + rp[ctx][0]:16.0f} ({DETECT + rp[ctx][1]:5.0f})  " for ctx in CTXS)
        print(f"   {dev:8} {S:4}  {DETECT:7.1f} {sync:7.1f}  {cells}  {DETECT + reload_s(lay) + rp[2048][1]:7.0f} "
              f"(read {reload_s(lay):.0f} s)")
        print(f"   {'':8} prefill stage {prefill_stage(x, dev, lay) * 1e3:.0f} ms per token per stage; "
              f"decode {tok:.2f} s per token")
        res[dev].update(tok=tok, rp=rp, lay=lay, S=S)
    print()

    print("5. Cost while nothing fails, per token")
    for dev in DEVICES3:
        S = best[dev]
        x, lay = L[dev]["model"], L[dev][S]
        r, tok = N_MAX // S, lay["ms"] / 1e3
        full, rep = state_bytes(x.c, lay["ranges"], lay["P"])
        print(f"   {dev:8} {S} x {r}, link {x.rate * 8 / 1e6:g} Mbit/s, token {tok:.2f} s:")
        for name, b in (("sync full", full), ("sync replay", rep)):
            uni = b * (r - 1) / x.rate
            print(f"     {name:12} {b / 1024:7.1f} KiB per node per replica: to {r - 1} replicas {1e3 * uni:6.1f} ms "
                  f"({100 * uni / tok:.1f}% of a token) one after another, {1e3 * b / x.rate:5.1f} ms "
                  f"({100 * b / x.rate / tok:.2f}%) as one multicast")
        print(f"     {'shadow':12} nothing more sent by a primary (the replicas take the stage's multicast partial "
              f"sums; replica k passes to replica k of the next stage); every replica computes: {r}x the energy, "
              f"the same time")
        print(f"     {'re-prefill':12} nothing (partial: each stage's input written to storage, "
              f"{x.HIDDEN / 1024:.0f} KiB per token per stage)")
    print()

    print("6. Nodes failing and coming back (each on average once per MTTF): fraction of time paused, ctx 2048")
    for dev in DEVICES3:
        S, tok, rp = best[dev], res[dev]["tok"], res[dev]["rp"]
        cells = []
        for h in MTTF_H:
            per_h = S / h
            for name, p in (("shadow", DETECT), ("sync", DETECT + tok), ("re-prefill", DETECT + rp[2048][0]),
                            ("partial", DETECT + rp[2048][1])):
                cells.append(f"{name} {100 * min(1, per_h * p / 3600):.2f}%")
        print(f"   {dev:8} {S}: " + "; ".join(f"MTTF {h} h ({S / h:.1f} pauses/h): "
                                          + ", ".join(cells[i * 4:(i + 1) * 4]) for i, h in enumerate(MTTF_H)))
    print()

    print("7. After failovers a stage can span access switches, where multicast does not reach: its all-reduces")
    print("   over TCP (each partial sum sent P - 1 times) and the fabric: slower per token if every stage spans two "
          "switches")
    for dev in DEVICES3:
        S = best[dev]
        x, lay = L[dev]["model"], L[dev][S]
        P, tok = lay["P"], lay["ms"] / 1e3
        extra = (1 - x.kappa) * (P - 1) * x.M_VEC / x.rate + 2 * md.FABRIC_DELAY
        tot = x.m.L * md.ALLREDUCES * extra
        frac = {f: 1 - (1 - f) ** P for f in (0.05, 0.1, 0.3)}
        print(f"   {dev:8} {S}: +{1e3 * extra:.2f} ms per all-reduce, +{100 * tot / tok:.0f}% per token; stages "
              f"spanning two switches after losing 5/10/30% of nodes (no moves back): "
              + " / ".join(f"{100 * v:.0f}%" for v in frac.values()))
    fig(res, L, best)


def fig(res, L, best):
    colors = {"pi4": fg.S[0], "zero2w": fg.S[1], "duo256m": fg.S[2]}
    fig_, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    pct = [100 * f for f in F_GRID]

    def keys(ax, styles, loc):
        """a legend of line styles alone, in ink: the devices are told apart by colour below"""
        hs = [plt.Line2D([], [], color=c, ls=ls, lw=w) for _, ls, w, c in styles]
        ax.legend(hs, [n for n, *_ in styles], fontsize=8, loc=loc, handlelength=2.6)
    ax = axes[0]
    for dev in DEVICES3:
        S = best[dev]
        r = N_MAX // S
        ax.plot(pct, [p_replicas(f, S, r) for f in F_GRID], color=colors[dev], lw=1.2, ls=":")
        ax.plot(pct, [p_store(f, S, r, STORE[0], N_MAX) for f in F_GRID], color=colors[dev], lw=2)
        ax.plot(pct, [p_nodes(f, N_MAX, S) for f in F_GRID], color=colors[dev], lw=1.5, ls="--")
    ax.plot(pct, [p_replicas(f, 512, 1) for f in F_GRID], color=fg.INK2, lw=1.2, ls="-.")
    keys(ax, [("A: stores its own shard", ":", 1.2, fg.INK),
              (f"C: its own + {STORE[0] - 1} more", "-", 2, fg.INK),
              ("B: the whole model", "--", 1.5, fg.INK),
              ("512 nodes, no replicas", "-.", 1.2, fg.INK2)], "center left")
    ax.set_xlabel("% of nodes killed at once (each independently)")
    ax.set_ylabel("probability the model is alive")
    ax.set_title("Killed at once")
    ax = axes[1]
    for dev in DEVICES3:
        S = best[dev]
        d = res[dev]["dead_by"]
        ax.plot([100 * k / N_MAX for k in range(len(d))], [1 - v for v in d], color=colors[dev], lw=1.2, ls=":")
        dc = res[dev]["dead_by_c"]
        kb = 100 * (N_MAX - S + 1) / N_MAX
        ax.plot([100 * k / N_MAX for k in range(len(dc))] + [kb, 100], [1 - v for v in dc] + [0, 0],
                color=colors[dev], lw=2)
        ax.plot([0, kb, kb, 100], [1, 1, 0, 0], color=colors[dev], lw=1.5, ls="--")
    keys(ax, [("A", ":", 1.2, fg.INK), (f"C (c = {STORE[0]})", "-", 2, fg.INK), ("B", "--", 1.5, fg.INK)],
         "center left")
    ax.set_xlabel("% of nodes killed one after another")
    ax.set_ylabel("probability the model is alive")
    ax.set_title("Killed one at a time, shards moved in between")
    ax = axes[2]
    hs = [6 * 2 ** (i / 4) for i in range(0, 41)]
    styles = [("shadow", "-", 2), ("sync (replay)", "--", 1.5), ("partial re-prefill", "-.", 1.5),
              ("re-prefill", ":", 1.5)]
    for dev in DEVICES3:
        S, tok, rp = best[dev], res[dev]["tok"], res[dev]["rp"]
        pause = {"shadow": DETECT, "sync (replay)": DETECT + tok, "partial re-prefill": DETECT + rp[2048][1],
                 "re-prefill": DETECT + rp[2048][0]}
        for name, ls, w in styles:
            ax.plot(hs, [100 * (1 - min(1, S / h * pause[name] / 3600)) for h in hs], color=colors[dev], ls=ls, lw=w)
    keys(ax, [(n, ls, w, fg.INK) for n, ls, w in styles], "lower right")
    ax.set_xscale("log")
    ax.set_xticks([6, 24, 168, 720, 4320])
    ax.set_xticklabels(["6 h", "1 day", "1 week", "1 month", "6 months"])
    ax.minorticks_off()
    ax.set_xlabel("each node fails on average once per")
    ax.set_ylabel("% of time answering (context 2048)")
    ax.set_title("Nodes failing and coming back: pauses")
    ax.set_ylim(0, 102)
    devs = [plt.Line2D([], [], color=colors[d], lw=2.5) for d in DEVICES3]
    fig_.legend(devs, [f"{NAMES[d]}: {best[d]} positions x {N_MAX // best[d]} replicas" for d in DEVICES3],
                loc="lower left", ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(0.04, 0.97))
    fg.footer(fig_, f"analysis/survival_odds.py: N = {N_MAX} nodes, S positions (the fastest layout that fits) "
                    f"x r replicas in memory, c = {STORE[0]} shards stored per device (C); detection {DETECT} s; "
                    f"math model fitted on pi5 runs, emulator/devices.py; 2026-12-08 (provisional)")
    out = ROOT / "docs" / "figures" / "survival_odds.svg"
    fig_.savefig(out, bbox_inches="tight", pad_inches=0.15, metadata={"Date": None})
    plt.close(fig_)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", metavar="LIST", required=True, help="the runs the math model is fitted on")
    main(ap.parse_args().fit)
