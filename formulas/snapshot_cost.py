"""Snapshots of the KV cache, one after every E-th step (protocol/optimize/snapshots.h): what they cost, what they save.

kept        the nodes on a shard take them; every node that stores the shard's weights keeps the latest, with what
            installing it needs up to it: the shard's partial sums of the handoff, and the log that all nodes of the
            shard's stage have alike. A storage has, at the most, two snapshots of each of the c shards it stores, the
            partial sums of the c - 1 its node is not on, and the log of each stage it stores shards of
the upkeep  an epoch (E steps) a node takes, of each of those c - 1 shards, a snapshot and E partial sums, and of each
            stage of theirs but its own E steps of the log; it gives as much on average:
            (c - 1) (sent(b) + E sent(partial)) + stages E sent(a step of the log) bytes on the wire. A step of the
            log is what a node lacks that is to install a snapshot past it (replay.filled_values), less one value: the
            stage beside has the output that passes between the two in its own log. Its shares: of the uplink; of the
            core, by the values: what one takes of who gives it (an ask, its answer read of the storage, its pieces)
            and of who takes it (an ask, its pieces); of the storage, c snapshots written and what it took
... beside  the tokens: a node takes one kind after another, ten names at a time (NAMES), each asked for at the tick
            after the one in whose place it goes. While it lasts every stretch of a token's compute is drawn out by the
            core's work for the upkeep, on top of the token's own, and goes by the longest of the P nodes'; and every
            value waits for what an uplink of the P has handed its link ahead, and a datagram. Of the P one is always at
            the small values, so a snapshot's time counts as theirs. The longest goes by who asks whom. The nodes that
            store the same shards take them in turn, each from the shard a stage after its own on
            (Snapshots::choose_pull): all begin with the log of the stage beside, go in step from there on, each gives
            to one, and the longest has half a value more to give than the mean. So it is where a node stores whole
            stages, or shards of one alone. Not reckoned: the last stage has no partial sums to give, so its nodes run
            on to those who take the next shards; of 4 stages that is every fourth node, of 20 nothing is seen of it
installed   a snapshot read of the node's own storage (link.read_s) and copied into the compute side, its bytes
            twice at COPY_GB_S: what the simulator charges (simulator/node/compute.cpp)
a shard with no node left, n steps made: the node sent there is ready (shard_lost.ready_s) and replays n steps. With
            a snapshot of step b in its storage, and its log whole up to b: ready, installed, and the steps after b
            replayed. b is the last step a snapshot is taken after that is `behind` epochs back: 0 if the copy of
            the latest has come, which the upkeep's share of an epoch says; before the first, nothing is saved
... without the log: of a node that comes from another stage and does not store the shard, or whose storage was
            emptied. The snapshot is installed only once the log is whole up to b. It fills those steps while the
            weights are read, a step in f', and the storage writes them, w each, and reads the weights by turns: the
            load takes L = R / (1 - w / f'). Then a step is filled in f (replay.backfill_s). Installed at
            max(R + b w, b f + L (1 - f / f')) after it came: the stop grows with the steps made, by w a step at
            first, then by f. Were the log not kept, it would for whoever comes from another
            stage: of those that store a vacant shard's weights the nodes of its own stage are P - 1 of c - 1
... wiped   a node whose storage was wiped pulls its shards, then stage by stage the log and shard by shard the partial
            sums and the snapshot. Sent to a shard before it has these, it fills the log for its step, and the partial
            sums with it: those that give the log store every shard of their stage, so they have them too, and are asked
            for them beside it (Holders::next_candidate). Were the log not kept, they would be there already or come
            meanwhile. So it installs later by one value more a step and a snapshot at the most (wiped_later_s), if it
            is sent there while it takes that stage's log or what follows it (wiped_window_s)
... pulled  the node sent there does not store the shard: it pulls the weights first. The first copy takes every
            provider slot where so many nodes give it (link.MAX_PROVIDERS), so the log is filled only after: the two
            add up
"""

import math

from . import facts, link, log, replay, shard_lost, snapshot, survival, token_time

COPY_GB_S = 0.5  # the simulator's (snapshot_copy_gb_s): a KV cache copied out of or into the compute side
NAMES = 2 * link.MAX_PROVIDERS  # small values a node has asked for at a time (max_fetched_names)
STAGE_OF = {"stage0": 0, "attention": 1, "other": 2}  # a stage of each kind (snapshot.of_stage)


def partial_bytes() -> float:
    """a shard's partial sum of the handoff, a token"""
    return facts.profile()["partial_bytes"]


def hops() -> int:
    """the values a token waits for in turn: two rounds of slices an all-reduce, one of a sum of a piece; the handoff's
    two; the head's input, its sum and the token"""
    G, piece = facts.layout()[0], facts.plan().format["piece_bytes"]
    return sum(2 if b > piece else 1 for g in range(G) for b in log.allreduces(g)) + 2 * (G - 1) + 3


def copy_s(b: int) -> float:
    return 2 * b / (COPY_GB_S * 1e9)


def install_s(b: int) -> float:
    return link.read_s(b) + copy_s(b)


def stages_beside(c: int) -> list[int]:
    """by node, at home: of how many stages but its own it stores shards"""
    _, P, S = facts.layout()
    starts = survival.block_starts(S, c)
    return [(end - 1) // P - at // P for at, end in zip(starts, starts[1:], strict=False) for _ in range(at, end)]


def kept_values(stage: int = 1) -> list[float]:
    """the bytes of what is taken of a step of the log of a stage beside, one each"""
    values = replay.filled_values(stage, installs=True)
    values.remove(facts.profile()["handed_bytes"])
    return values


def log_sent_bytes(c: int) -> float:
    """a step of the logs kept of the stages beside, on the wire: the mean of the nodes"""
    beside = stages_beside(c)
    return sum(beside) / len(beside) * sum(link.sent_bytes(b) for b in kept_values())


def partial_sums(c: int) -> float:
    """those a node takes of a step: one of each other shard it stores, the last stage's aside; the mean of the nodes"""
    G = facts.layout()[0]
    return (c - 1) * (G - 1) / G


def core_s(b: float, bulk: bool = False) -> tuple[float, float, float]:
    """a value's work: who takes it; who gives it, before a piece of it leaves; as its pieces leave"""
    p, n = facts.profile(), math.ceil(b / facts.plan().format["piece_bytes"])
    into = facts.device()["core"][0] / 1e6
    ask, piece = (into + facts.core_ms(p[k]) for k in ("work_message", "work_bulk_in" if bulk else "work_piece_in"))
    n += math.ceil(n / link.max_parity_group())
    return (ask + n * piece) / 1e3, (ask + facts.core_ms(p["work_call"])) / 1e3, n * link.piece_sent_ms() / 1e3


def round_s(b: float) -> float:
    """NAMES values of b bytes, from the ask of one to the ask of the next in its place"""
    sent_s = link.sent_bytes(b) * 8 / link.uplink_bps()
    alone_s = own_s = 2 * link.mean_one_way_s() + link.read_s(b) + link.tick_s() / 2 + sent_s / 2
    for _ in range(20):  # (behind those asked for at the same tick, which are as many as came within one)
        own_s = alone_s + min(NAMES, NAMES * link.tick_s() / own_s) * sent_s / 2
    return max(own_s, NAMES * sent_s)


def beside_core(b: float) -> float:
    """values of b bytes copied: the share of a core that they take, those it takes and as many that it gives"""
    return NAMES / round_s(b) * sum(core_s(b))


@facts.cached
def later_s(b: float) -> float:
    """a token beside values of b bytes copied: how much later"""
    token = token_time.Token(token_time.target(), token_time.NAMES)
    inputs, computed_s = token.inputs, token.compute() / 1e3
    own = token.polls / inputs.T * inputs.msg + inputs.tk / inputs.tick  # the core's share of the token's asks
    stretches = sum(len(a) + 2 for a in inputs.allreduces) - 1
    drawn_out_s = (computed_s + stretches * core_s(b)[1] / 2) / (1 - own - beside_core(b))
    return drawn_out_s - computed_s / (1 - own) + hops() * (link.handed_ahead_s() + link.datagram_s())


def lasts_s(c: int, E: float, b: float, logs: bool = True) -> list[tuple[float, float]]:
    """an epoch's upkeep, its snapshots of b bytes: how long a node takes the partial sums and the snapshots, and the
    logs, each with the bytes of a small value of it"""
    part, beside = partial_bytes(), stages_beside(c)
    # what is asked for at the tick after the last partial sum of a shard, and that sum's round, half of it alone
    snapshot_s = link.value_s(b) + link.tick_s() / 2 + round_s(part) / 2
    lasts = [(E * partial_sums(c) / NAMES * round_s(part) + (c - 1) * snapshot_s, part)]
    if logs and any(beside):
        kept = kept_values()
        size, steps = sum(kept) / len(kept), E * sum(beside) / len(beside)
        lasts.append((steps * len(kept) / NAMES * round_s(size), size))
    return lasts


def beside_s(c: int, E: float, b: float, logs: bool = True) -> float:
    """... what it adds to the tokens it goes beside"""
    token = token_time.MEASURED_DEFAULT_S
    return sum(s / (token + later_s(size)) * later_s(size) for s, size in lasts_s(c, E, b, logs))


def core_beside(c: int, E: float, b: float) -> list[tuple[float, float, float]]:
    """... of the partial sums and the snapshots, and of the logs: how long it lasts, the seconds of a core that it
    takes, the share of the core meanwhile"""
    part_s = E * partial_sums(c) * sum(core_s(partial_bytes())) + (c - 1) * sum(core_s(b, bulk=True))
    beside = stages_beside(c)
    logs_s = E * sum(beside) / len(beside) * sum(sum(core_s(v)) for v in kept_values())
    works = [part_s, logs_s]
    return [(s, work_s, work_s / s) for (s, _), work_s in zip(lasts_s(c, E, b), works, strict=False)]


def upkeep(c: int, E: float, n: int, kind: str = "attention", logs: bool = True) -> tuple[float, ...]:
    """(bytes on the wire a node gives, and takes, an epoch; its share of the uplink, of the core, of the storage; what
    a token is slower), the snapshots those of n positions. logs: with the logs of the stages beside"""
    return upkeep_of(c, E, snapshot.bytes_at(STAGE_OF[kind], n), logs)


def upkeep_of(c: int, E: float, b: float, logs: bool = True) -> tuple[float, ...]:
    """... the snapshots of b bytes"""
    part, up = partial_bytes(), link.uplink_bps() / 8
    token, epoch = token_time.MEASURED_DEFAULT_S, E * token_time.MEASURED_DEFAULT_S
    log_sent, beside = (log_sent_bytes(c), stages_beside(c)) if logs else (0.0, [0])
    stages = sum(beside) / len(beside)
    wire = (c - 1) * link.sent_bytes(b) + E * (partial_sums(c) * link.sent_bytes(part) + log_sent)
    of_a_step = partial_sums(c) * sum(core_s(part)) + stages * sum(sum(core_s(v)) for v in kept_values())
    core = ((c - 1) * sum(core_s(b, bulk=True)) + E * of_a_step) / epoch
    log_written_s = stages * log.on_storage_s(kept_values())
    storage = (c * b + partial_sums(c) * E * part) / (facts.device()["storage_mbs"] * 1e6) / epoch
    return wire, wire / up / epoch, core, storage + log_written_s / token, beside_s(c, E, b, logs) / epoch


def least_epoch(c: int, share: float, n: int) -> float:
    """the least E with which the upkeep of the largest snapshots takes no more than `share` of an uplink"""
    token, up = token_time.MEASURED_DEFAULT_S, link.uplink_bps() / 8
    rest = share * up * token - partial_sums(c) * link.sent_bytes(partial_bytes()) - log_sent_bytes(c)
    return (c - 1) * link.sent_bytes(snapshot.max_bytes(n)) / rest if rest > 0 else float("inf")


def boundary_s(c: int, E: int, n: int, logs: bool = True) -> tuple[float, float, float]:
    """What the upkeep of an epoch's snapshots, those of n positions, adds to the tokens it goes beside: seconds, (the
    mean of the stages, the least of them, the most)"""
    G = facts.layout()[0]
    each = [upkeep_of(c, E, snapshot.bytes_at(g, n), logs)[-1] * E * token_time.MEASURED_DEFAULT_S for g in range(G)]
    return sum(each) / G, min(each), max(each)


def partials_uplink(c: int) -> float:
    """the share of an uplink that the partial sums of the other shards take, a step each: what no epoch saves"""
    return partial_sums(c) * link.sent_bytes(partial_bytes()) / (link.uplink_bps() / 8) / token_time.MEASURED_DEFAULT_S


def logs_uplink(c: int) -> float:
    """... and the logs of the stages beside"""
    return log_sent_bytes(c) / (link.uplink_bps() / 8) / token_time.MEASURED_DEFAULT_S


def kept_logs_bytes(c: int, n: int) -> float:
    """a storage's logs of the stages beside its node's, of a request of n steps, at the most"""
    return max(stages_beside(c)) * n * sum(kept_values())


def kept_bytes(c: int, n: int) -> float:
    """a storage's snapshots, and the partial sums and logs kept with them, of a request of n steps, at the most"""
    return c * 2 * snapshot.max_bytes(n) + (c - 1) * n * partial_bytes() + kept_logs_bytes(c, n)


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
    if steps <= 0:
        return 0.0
    written_s = log.on_storage_s(replay.filled_values(stage, installs=True))
    alone_s, loading_s = (replay.backfill_s(stage, 1, facts.layout()[1] - 1, True, x) for x in (False, True))
    load_s = link.load_s() / (1 - written_s / loading_s)
    return max(steps * written_s, steps * alone_s + load_s * (1 - alone_s / loading_s) - link.load_s())


def wiped_later_s(b: float, stage: int = 1) -> float:
    """a node wiped and sent to a shard as it was taking the log of its stage: how much later at the most it installs
    the snapshot after b steps than one that keeps no logs"""
    values = len(replay.filled_values(stage, installs=True))
    one_more_s = replay.backfill_s(stage, 1, facts.layout()[1] - 1, True) / values
    return b * one_more_s + link.value_s(snapshot.max_bytes(round(b)))


def wiped_window_s(b: float, values: list[float] | None = None) -> float:
    """... for how long after the wipe's pulls of the weights that may befall it, a stage. values: of a step of the
    log, their bytes (None: kept_values)"""
    values = kept_values() if values is None else values
    return b / NAMES * sum(round_s(v) for v in values) + wiped_later_s(b)


def stop_s(
    n: int,
    E: int = 0,
    behind: int = 0,
    stage: int | None = None,
    positions: int | None = None,
    without_log: bool = False,
) -> float:
    """a shard with no node left after n steps: seconds until the node sent there, which stores its weights, has
    replayed as far. E 0: no snapshots. stage: the shard's (None: the mean of the stages). without_log: it has
    none of the stage's log"""
    step = replay.mean_step_s() if stage is None else replay.step_s(stage)
    b = last_snapshot(n, E, behind) if E else None
    if b is None:
        return shard_lost.ready_s() + n * step
    at = positions if positions is not None else b + 1
    size = snapshot.max_bytes(at) if stage is None else snapshot.bytes_at(stage, at)
    later = installed_later_s(b + 1, 1 if stage is None else stage) if without_log else 0
    return shard_lost.ready_s() + later + install_s(size) + (n - 1 - b) * step


def pulled_stop_s(n: int, E: int, providers: int = link.MAX_PROVIDERS, askers: int = 1) -> float:
    """stop_s where the node sent there does not store the shard, and pulls the weights of so many, beside so many"""
    return link.pull_s(providers, askers) + stop_s(n, E, without_log=True)


def slower_over(c: int, E: int, n: int, logs: bool = True) -> float:
    """what a request of n tokens takes longer, of its time: each epoch the upkeep of its own snapshots,
    the mean of a stage with an attention layer and one without"""
    kinds = "attention", "other"
    return sum(upkeep(c, E, b, kind, logs)[-1] for b in range(E, n + 1, E) for kind in kinds) / len(kinds) * E / n


def mean_stop_s(n: int, E: int = 0) -> float:
    """stop_s on average, the shard lost at any step of a request of n tokens, whoever stores it sent there"""
    return sum(stop_s(made, E) for made in range(1, n + 1)) / n


def mean_later_s(n: int, E: int) -> float:
    """how much longer the stop is where the one sent there has none of the log, the shard lost at any step"""
    return sum(stop_s(made, E, without_log=True) - stop_s(made, E) for made in range(1, n + 1)) / n


def logs_cost_s(c: int, E: int, n: int) -> float:
    """what the logs of the stages beside make a request of n tokens longer by, nothing lost"""
    return (slower_over(c, E, n) - slower_over(c, E, n, logs=False)) * n * token_time.MEASURED_DEFAULT_S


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
        facts.say(f"kept_c{c}_mb", kept, "a storage's snapshots, and what is kept with them, at the most")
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
        all_three = f"{stop_s(made, 128, without_log=True):.1f},{stop_s(made, 128):.1f},{pulled_stop_s(made, 128):.1f}"
        facts.say(f"stop_e128_after_{made}_s", all_three, "had it none of the log; has it; pulls the weights first")
    facts.say("installed_later_s", ",".join(f"{installed_later_s(b):.1f}" for b in (128, 896, n)), "of 128, 896, all")
    written_s = log.on_storage_s(replay.filled_values(1, True))
    filled_out = next(b for b in range(1, n) if installed_later_s(b) > b * written_s + 1e-9)
    facts.say("filled_within_load", f"{filled_out - 1}", "steps: with more the filling is what it waits for")

    steps = 128, 1024, n
    longer = ",".join(f"{wiped_later_s(b):.1f}" for b in steps)
    facts.say("wiped_later_s", longer, "sent there as it takes the log, after so many steps: at the most")
    facts.say("wiped_window_s", ",".join(f"{wiped_window_s(b):.0f}" for b in steps), "... for how long, a stage")

    c = facts.SHARDS_PER_NODE
    facts.say("from_another_stage", f"{from_another_stage(c) * 100:.0f}%", "of those sent to a vacant shard")
    facts.print_heading(f"{c} shards a node: the log of the stage beside kept, a snapshot every 128 steps")
    facts.say("logs_step_kb", f"{sum(kept_values()) / 1e3:.1f},{log_sent_bytes(c) / 1e3:.1f}", "a step: kept, as sent")
    facts.say("logs_uplink", f"{logs_uplink(c) * 100:.2f}%", "of an uplink")
    of_storage, slower = (upkeep(c, 128, n)[i] - upkeep(c, 128, n, logs=False)[i] for i in (3, 4))
    shares = f"{of_storage * 100:.2f}%,{slower * 100:.2f}%"
    facts.say("logs_storage_slower", shares, "of the storage, written, and read for others as much; a token slower")
    facts.say("logs_kept_gb", f"{kept_logs_bytes(c, n) / 1e9:.2f}", "a request")
    for m in (512, n):
        longer_s, later_s = logs_cost_s(c, 128, m), mean_later_s(m, 128)
        saved = [later_s, from_another_stage(c) * later_s]
        facts.say(f"logs_cost_{m}_s", f"{longer_s:.1f}", f"{m} tokens take longer, nothing lost")
        both = ",".join(f"{saved_s:.1f}" for saved_s in saved)
        facts.say(f"logs_saved_{m}_s", both, "a stop shorter: who comes is of another stage; whoever comes")
        both = ",".join(f"{longer_s / saved_s:.1f}" for saved_s in saved)
        facts.say(f"logs_paid_after_{m}", both, "such stops a request")
    facts.print_heading(f"{c} shards a node: a snapshot after every step")
    whole = upkeep(c, 1, n)[1]
    facts.say("every_step_whole", f"{whole * 100:.0f}%", "of an uplink, a stage with an attention layer, all positions")
    least = ",".join(f"{upkeep(c, 1, 1, kind)[1] * 100:.0f}%" for kind in STAGE_OF)
    facts.say("every_step_one_position", least, "... what does not grow and a position: " + ", ".join(STAGE_OF))
    facts.say("least_epoch_sendable", f"{least_epoch(c, 1.0, n):.1f}", "E from which an uplink carries the upkeep")
    facts.say("partials_uplink", f"{partials_uplink(c) * 100:.2f}%", "of an uplink: the other shards' partial sums")
    for shards, E in ((8, 16), (8, 128), (32, 32)):  # (the first of a request whose prompt is 18 tokens)
        mean, low, high = boundary_s(shards, E, 18 + E, logs=False)  # (as measured: the logs were not kept)
        cost = f"{mean:.2f},{low:.2f},{high:.2f}"
        facts.say(f"boundary_c{shards}_e{E}_s", cost, "an epoch's upkeep adds: the stages' mean, least, most")
    both = ",".join(f"{boundary_s(32, 128, 18 + 128, logs)[0]:.2f}" for logs in (False, True))
    facts.say("boundary_c32_e128_s", both, "... the mean: without the logs, with them")
    size = snapshot.bytes_at(STAGE_OF["attention"], 18 + 128)
    for what, (lasts, work_s, share) in zip(("partials", "logs"), core_beside(c, 128, size), strict=True):
        told = f"{lasts:.0f},{work_s:.1f},{share * 100:.0f}%"
        facts.say(f"boundary_{what}_core", told, "past a boundary: lasts, seconds of a core, the share meanwhile")
    facts.print_heading(f"over a request, {c} shards a node: how much longer, and a stop on average")
    facts.say("over_2048_e128_c8", f"{slower_over(8, 128, n) * 100:.2f}%", "8 shards a node, every 128 steps")
    for m in (512, n):
        facts.say(f"stop_none_mean_{m}_s", f"{mean_stop_s(m):.0f}", f"no snapshots, {m} tokens")
        for E in (32, 64, 128, 256, 512):
            both = f"{slower_over(c, E, m) * 100:.2f}%,{mean_stop_s(m, E):.0f}"
            facts.say(f"over_{m}_e{E}", both, f"{m} tokens, a snapshot every {E} steps")


if __name__ == "__main__":
    main()
