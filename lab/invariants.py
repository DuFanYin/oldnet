"""Survival checks on a run, from its nodes' logs (docs/survival.md, Faults and checks): the
invariants (every seat's nodes end each sequence with the same state, one primary per seat and
generation, a node cut off and back fenced), whether the repairs brought every seat back to its
copies and stored shares, what the nodes did about the faults and how long each recovery's phases
took. lab/run.py calls them after a run with copies or stored shares; the tokens themselves it
checks against the references.

The nodes log what these read: "node N: seat Q: sequence S round R ends at P, state H" (or "ends
behind": a new primary that dropped its last step when it took over), "node N:
primary of seat Q gen G", "node N: seat Q gen G [members] voters [...]", "node N: stores seat Q's
share now", and one line per recovery (RECOVERY, PHASE_RE).
"""
import re
from pathlib import Path

STATE_RE = re.compile(r"node (\d+): seat (\d+): sequence (\d+) round (\d+) ends at (\d+), state ([0-9a-f]+)")
BEHIND_RE = re.compile(r"node (\d+): seat (\d+): sequence (\d+) round (\d+) ends behind")
PRIMARY_RE = re.compile(r"node (\d+): primary of seat (\d+) gen (\d+)")


RECOVERY = {"took over (L1)": "takes over seat", "claimed (L2)": "claims seat", "computed again": "computed again "
            "from its start as round", "copies dropped": "drops copy", "moved back": "moves to node",
            "fenced": "fenced:", "joined": "joins seat", "stored again": "stores seat", "watchdog": "no progress for",
            "changes not passed": ", no change"}


PHASE_RE = re.compile(r"node \d+: (takes over seat|drops copy|claims seat)[^:]*: (?:silent (\d+) ms, )?vote (\d+) ms"
                      r"(?:, load (\d+) ms)?")


def recoveries(outs):
    """what the nodes did about the faults, counted from their logs"""
    texts = [Path(o).read_text() for o in outs.values()]
    return {k: sum(t.count(pat) for t in texts) for k, pat in RECOVERY.items()}


def phases(outs):
    """the phases of each recovery, from the nodes'
    logs: [(kind, silent ms, vote ms, load ms)], wall clock"""
    out = []
    for o in outs.values():
        for m in PHASE_RE.finditer(Path(o).read_text()):
            kind = {"takes over seat": "L1", "drops copy": "copy", "claims seat": "L2"}[m[1]]
            out.append((kind, int(m[2] or 0), int(m[3]), int(m[4] or 0)))
    return out


ENTRY_RE = re.compile(r"node \d+: seat (\d+) gen (\d+)(?: loading)? \[([^\]]*)\]")
STORES_RE = re.compile(r"node (\d+): stores seat (\d+)'s share now")


def check_redundancy_of(outs, S, alive, target, store):
    """(ok, [(seat, what, have, want)]): each seat's newest entry in any node's log has at least
    min(target, alive / S) members alive; with store > 1, at least min(target x store, alive) nodes
    alive store each seat, as at the start (the plan's storers and those that logged a copy made)"""
    newest, storers = {}, {q: set() for q in range(S)}
    n_nodes = len(outs)
    for i in range(n_nodes):
        for j in range(store):
            storers[(i % S + j) % S].add(i)
    for o in outs.values():
        txt = Path(o).read_text()
        for m in ENTRY_RE.finditer(txt):
            q, g = int(m[1]), int(m[2])
            if q not in newest or g > newest[q][0]:
                newest[q] = (g, [int(x.rstrip("x")) for x in m[3].split()])
        for m in STORES_RE.finditer(txt):
            storers[int(m[2])].add(int(m[1]))
    want_m = min(target, len(alive) // S)
    short = []
    for q in range(S):
        mem = newest.get(q, (1, [i for i in range(n_nodes) if i % S == q]))[1]
        have = len([x for x in mem if x in alive])
        if have < want_m:
            short.append((q, "members", have, want_m))
        st = len(storers[q] & alive)
        want_s = min(target * store, len(alive)) if store > 1 else 0
        if st < want_s:
            short.append((q, "storers", st, want_s))
    return not short, short


def check_survival_of(t, outs, S, on, hit=(), healed=()):
    """With copies or stored shares: every seat's nodes still there at the end of each sequence have
    the same state (the hash each logs), and every seat has one (or a member that ended behind); one
    node was primary of each (seat, generation); a node cut off and back stopped (fenced) if its seat
    went on without it. True if so, or without copies."""
    if not on:
        return True
    ends, prim = {}, {}         # (seat, seq) -> {node: (round, n_past, hash)}; (seat, gen) -> {nodes}
    behind = set()              # (seat, seq) a member ended behind
    texts = {i: Path(o).read_text() for i, o in outs.items()}
    for i, txt in texts.items():
        for m in PRIMARY_RE.finditer(txt):
            prim.setdefault((int(m[2]), int(m[3])), set()).add(int(m[1]))
        if i in hit and i not in healed:
            continue
        for m in STATE_RE.finditer(txt):
            ends.setdefault((int(m[2]), int(m[3])), {})[int(m[1])] = (int(m[4]), int(m[5]), m[6])
        for m in BEHIND_RE.finditer(txt):
            behind.add((int(m[2]), int(m[3])))
    seqs = sorted({q for _, q in ends})
    # every seat's members that got to the end agree; a seat whose only member left took over and dropped
    # its last step (ended behind) has none to compare
    bad = [(s, q) for s in range(S) for q in seqs
           if len(set(ends.get((s, q), {}).values())) > 1 or ((s, q) not in ends and (s, q) not in behind)]
    two = {k: v for k, v in prim.items() if len(v) > 1}
    unfenced = [n for n in healed if "fenced" not in texts[n]
                and any(n not in v and k[1] > 1 for k, v in prim.items() if k[0] == n % S)]
    ok = bool(seqs) and not bad and not two and not unfenced
    t.data["survival_checks"] = {"states": not bad, "one_primary": not two, "fenced": not unfenced}
    t.log(f"survival: {len(seqs)} sequence(s), {S} seats: the nodes left of each seat end with the same state"
          + ("" if not bad else f" FAIL {bad[:8]}") + "; one primary per seat and generation"
          + ("" if not two else f" FAIL {sorted(two.items())[:4]}") + "; nodes back from a cut stopped"
          + ("" if not unfenced else f" FAIL {unfenced}") + (": PASS" if ok else ""))
    return ok
