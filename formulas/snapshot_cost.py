"""Snapshots of the KV cache, one after every E-th step (protocol/optimize/snapshots.h): what they cost, what they save.

kept        the nodes on a shard take them; every node that stores the shard's weights keeps the latest, with the
            shard's partial sums of the handoff up to it. A storage has, at the most, two snapshots of each of the c
            shards it stores and the partial sums of the c - 1 its node is not on
the upkeep  an epoch (E steps) a node takes, of each of those c - 1 shards, a snapshot and E partial sums, and gives
            as much on average: (c - 1) (sent(b) + E sent(partial)) bytes on the wire. Its shares: of the uplink;
            of the core, giving and taking (link.stream_core_share); of the storage, c snapshots written and what
            it took. A token is slower by the core's share, and by every hop of its chain waiting a tick and a
            datagram behind a piece of the upkeep while an uplink carries it
installed   a snapshot read of the node's own storage (link.read_s) and copied into the compute side, its bytes
            twice at COPY_GB_S: what the simulator charges (simulator/node/compute.cpp)
a shard with no node left, n steps made: the node sent there is ready (shard_lost.ready_s) and replays n steps. With
            a snapshot of step b in its storage, and its log whole up to b: ready, installed, and the steps after b
            replayed. b is the last step a snapshot is taken after that is `behind` epochs back: 0 if the copy of
            the latest has come, which the upkeep's share of an epoch says; before the first, nothing is saved
... from another stage: its log of the stage is empty, and the snapshot is installed only once the log is whole up to
            b. It fills those steps while the weights are read, and the storage writes them before it goes on
            reading: installed at max(R + b w, b f) after it came, w a step written, f a step filled
            (replay.backfill_s). So the stop grows with the steps made, by w a step at first, then by f. Of those that
            store a vacant shard's weights the nodes of its own stage are P - 1 of c - 1
"""

from . import facts, link, log, replay, shard_lost, snapshot, token_time

COPY_GB_S = 0.5  # the simulator's (snapshot_copy_gb_s): a KV cache copied out of or into the compute side
STAGE_OF = {"stage0": 0, "attention": 1, "other": 2}  # a stage of each kind (snapshot.of_stage)


def partial_bytes() -> float:
    """a shard's partial sum of the handoff, a token"""
    return facts.profile()["partial_bytes"]


def hops() -> int:
    """the values a token waits for in turn: each stage's all-reduces and its handoff"""
    return sum(len(facts.profile()["allreduce"][g]) + 1 for g in range(facts.layout()[0]))


def copy_s(b: int) -> float:
    return 2 * b / (COPY_GB_S * 1e9)


def install_s(b: int) -> float:
    return link.read_s(b) + copy_s(b)


def upkeep(c: int, E: float, n: int, kind: str = "attention") -> tuple[float, ...]:
    """(bytes on the wire a node gives, and takes, an epoch; its share of the uplink, of the core, of the storage; what
    a token is slower), the snapshots those of n positions"""
    return upkeep_of(c, E, snapshot.bytes_at(STAGE_OF[kind], n))


def upkeep_of(c: int, E: float, b: float) -> tuple[float, ...]:
    """... the snapshots of b bytes"""
    part, up, down = partial_bytes(), link.uplink_bps() / 8, facts.device()["link_down_mbit"] * 1e6 / 8
    taking, giving = link.stream_core_share()
    token = token_time.MEASURED_DEFAULT_S
    wire = (c - 1) * (link.sent_bytes(b) + E * link.sent_bytes(part))
    epoch = E * token
    uplink = wire / up / epoch
    core = (wire / up * giving + wire / down * taking) / epoch
    storage = (c * b + (c - 1) * E * part) / (facts.device()["storage_mbs"] * 1e6) / epoch
    blocked = link.tick_s() + link.datagram_s()
    return wire, uplink, core, storage, core + uplink * hops() * blocked / token


def least_epoch(c: int, share: float, n: int) -> float:
    """the least E with which the upkeep of the largest snapshots takes no more than `share` of an uplink"""
    token, up = token_time.MEASURED_DEFAULT_S, link.uplink_bps() / 8
    rest = share * up * token - (c - 1) * link.sent_bytes(partial_bytes())
    return (c - 1) * link.sent_bytes(snapshot.max_bytes(n)) / rest if rest > 0 else float("inf")


def boundary_s(c: int, E: int, n: int) -> tuple[float, float, float]:
    """What the upkeep of an epoch's snapshots, those of n positions, adds to the tokens it goes beside: seconds, (the
    mean of the stages, the least of them, the most)"""
    G = facts.layout()[0]
    each = [upkeep_of(c, E, snapshot.bytes_at(g, n))[-1] * E * token_time.MEASURED_DEFAULT_S for g in range(G)]
    return sum(each) / G, min(each), max(each)


def partials_uplink(c: int) -> float:
    """the share of an uplink that the partial sums of the c - 1 other shards take, a step each: what no epoch saves"""
    return (c - 1) * link.sent_bytes(partial_bytes()) / (link.uplink_bps() / 8) / token_time.MEASURED_DEFAULT_S


def kept_bytes(c: int, n: int) -> float:
    """a storage's snapshots and partial sums of a request of n steps, at the most"""
    return c * 2 * snapshot.max_bytes(n) + (c - 1) * n * partial_bytes()


def last_snapshot(n: int, E: int, behind: int = 0) -> int | None:
    """the step of the snapshot gone on from, n steps made (0 to n - 1); None: none yet"""
    b = n // E * E - 1 - behind * E
    return b if b >= 0 else None


def replayed(n: int, E: int, behind: int = 0) -> int:
    b = last_snapshot(n, E, behind) if E else None
    return n if b is None else n - 1 - b


def from_another_stage(c: int = facts.SHARDS_PER_NODE) -> float:
    """the share of those sent to a vacant shard, one that stores it, that come from another stage"""
    return 1 - (min(facts.layout()[1], c) - 1) / (c - 1) if c > 1 else 1.0


def installed_later_s(steps: float, stage: int = 1) -> float:
    """how much later than the weights alone would be in a node installs a snapshot, its log lacking so many steps up
    to there"""
    written = steps * log.on_storage_s(replay.filled_values(stage, installs=True))
    filled = replay.backfill_s(stage, 1, facts.layout()[1] - 1, installs=True) * steps
    return max(written, filled - link.load_s())


def stop_s(
    n: int,
    E: int = 0,
    behind: int = 0,
    stage: int | None = None,
    positions: int | None = None,
    other_stage: bool = False,
) -> float:
    """a shard with no node left after n steps: seconds until the node sent there, which stores its weights, has
    replayed as far. E 0: no snapshots. stage: the shard's (None: the mean of the stages). other_stage: it comes from
    another stage, and has none of the log"""
    step = replay.mean_step_s() if stage is None else replay.step_s(stage)
    b = last_snapshot(n, E, behind) if E else None
    if b is None:
        return shard_lost.ready_s() + n * step
    at = positions if positions is not None else b + 1
    size = snapshot.max_bytes(at) if stage is None else snapshot.bytes_at(stage, at)
    later = installed_later_s(b + 1, 1 if stage is None else stage) if other_stage else 0
    return shard_lost.ready_s() + later + install_s(size) + (n - 1 - b) * step


def slower_over(c: int, E: int, n: int) -> float:
    """what a request of n tokens takes longer, of its time: each epoch the upkeep of its own snapshots,
    the mean of a stage with an attention layer and one without"""
    kinds = "attention", "other"
    return sum(upkeep(c, E, b, kind)[-1] for b in range(E, n + 1, E) for kind in kinds) / len(kinds) * E / n


def mean_stop_s(n: int, E: int = 0) -> float:
    """stop_s on average, the shard lost at any step of a request of n tokens, whoever stores it sent there"""
    other = from_another_stage()
    each = lambda made: other * stop_s(made, E, other_stage=True) + (1 - other) * stop_s(made, E)
    return sum(each(made) for made in range(1, n + 1)) / n


def main() -> None:
    G, P, _ = facts.layout()
    n = int(facts.plan().settings["n_ctx"])
    facts.print_heading(f"{G} x {P}; a snapshot of {n} positions {snapshot.max_bytes(n) / 1e6:.2f} MB at the most")
    most = snapshot.max_bytes(n)
    facts.say("install_ms", f"{install_s(most) * 1e3:.0f}", "the largest read of the own storage and copied in")
    facts.say("copy_ms", f"{copy_s(most) * 1e3:.1f}", "... the copy alone")
    facts.say("got_s", f"{link.value_s(most):.2f}", "... got of another node")
    for c in (8, 32):
        for E in (64, 128, 256):
            wire, uplink, core, storage, slower = upkeep(c, E, n)
            facts.say(
                f"upkeep_c{c}_e{E}",
                f"{wire / 1e6:.1f},{uplink * 100:.2f}%,{core * 100:.2f}%,{slower * 100:.2f}%",
                "MB an epoch, of the uplink, of the core, a token slower",
            )
        within = f"{least_epoch(c, 0.05, n):.0f}"
        facts.say(f"least_epoch_c{c}", within, "E from which the upkeep is within 5% of an uplink")
        kept = f"{kept_bytes(c, n) / 1e6:.0f}"
        facts.say(f"kept_c{c}_mb", kept, "a storage's snapshots and partial sums at the most")
    ready = shard_lost.ready_s()
    as_long = f"{ready / replay.mean_step_s():.0f}"
    facts.say("most_epoch_ready", as_long, "E whose steps replay as long as found and read")
    facts.print_heading("a shard with no node left: seconds until the node sent there has replayed as far")
    none = ",".join(f"{stop_s(m):.1f}" for m in (128, 512, 1024, n))
    facts.say("stop_none_s", none, f"no snapshots: 128, 512, 1024, {n} steps")
    for E in (64, 128, 256):
        mean = ready + install_s(most) + E / 2 * replay.mean_step_s()
        facts.say(
            f"stop_e{E}_s",
            f"{mean:.1f},{stop_s(2 * E - 1, E, positions=n):.1f},{stop_s(3 * E - 1, E, 1, positions=n):.1f}",
            "on average; at the most; at the most with the latest copy not come",
        )
    for made in (232, 1000, n):
        both = f"{stop_s(made, 128, other_stage=True):.1f},{stop_s(made, 128):.1f}"
        facts.say(f"stop_e128_after_{made}_s", both, "the node sent there from another stage; from its own")
    facts.say("installed_later_s", ",".join(f"{installed_later_s(b):.1f}" for b in (128, 896, n)), "of 128, 896, all")
    filled_out = link.load_s() / (installed_later_s(1e6) / 1e6 - log.on_storage_s(replay.filled_values(1, True)))
    facts.say("filled_within_load", f"{filled_out:.0f}", "steps: with more the filling is what it waits for")

    c = facts.SHARDS_PER_NODE
    facts.say("from_another_stage", f"{from_another_stage(c) * 100:.0f}%", "of those sent to a vacant shard")
    facts.print_heading(f"{c} shards a node: a snapshot after every step")
    whole = upkeep(c, 1, n)[1]
    facts.say("every_step_whole", f"{whole * 100:.0f}%", "of an uplink, a stage with an attention layer, all positions")
    least = ",".join(f"{upkeep(c, 1, 1, kind)[1] * 100:.0f}%" for kind in STAGE_OF)
    facts.say("every_step_one_position", least, "... what does not grow and a position: " + ", ".join(STAGE_OF))
    facts.say("least_epoch_sendable", f"{least_epoch(c, 1.0, n):.1f}", "E from which an uplink carries the upkeep")
    facts.say("partials_uplink", f"{partials_uplink(c) * 100:.2f}%", "of an uplink: the other shards' partial sums")
    for shards, E in ((8, 16), (8, 128), (32, 32)):  # (the first of a request whose prompt is 18 tokens)
        mean, low, high = boundary_s(shards, E, 18 + E)
        cost = f"{mean:.2f},{low:.2f},{high:.2f}"
        facts.say(f"boundary_c{shards}_e{E}_s", cost, "an epoch's upkeep adds: the stages' mean, least, most")
    facts.print_heading(f"over a request, {c} shards a node: how much longer, and a stop on average")
    facts.say("over_2048_e128_c8", f"{slower_over(8, 128, n) * 100:.2f}%", "8 shards a node, every 128 steps")
    for m in (512, n):
        facts.say(f"stop_none_mean_{m}_s", f"{mean_stop_s(m):.0f}", f"no snapshots, {m} tokens")
        for E in (32, 64, 128, 256, 512):
            both = f"{slower_over(c, E, m) * 100:.2f}%,{mean_stop_s(m, E):.0f}"
            facts.say(f"over_{m}_e{E}", both, f"{m} tokens, a snapshot every {E} steps")


if __name__ == "__main__":
    main()
