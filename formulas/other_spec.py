"""Another specification reckoned by the same sections: a model of some four hundred GB on boxes of 4 GB, the network
the same. No program was run of it, nothing of it was measured.

  the model    MODEL: DeepSeek-V3's published sizes (its config.json), 671 billion parameters, at BYTES_A_PARAMETER. By
               its layers what a node holds and reads of each, split evenly over the P nodes of a stage: attention, the
               shared expert and the router, the routed experts (a node reads its average share of a token's). Its KV
               cache is a latent, whole on each. Two all-reduces a layer, a hidden vector of 32-bit floats each
  the box      BOX: 3 GB for a node; what else differs of the research's device. Round numbers, supposed
  the link     the research's

From these the same two files are written as the research's layout has (the planning's data, the profile), and every
section reckons from them (facts.using). What the research's files have measured is taken over and is supposed too: what
ops take beside the reading (the same share of it), the graphs' sizes (as the hidden vector), the protocol's work an
input. What a stage computes after its output is left out: the token is a little longer for it.

The plan (planning/) divides the layers and reckons the memory: the program's own rules, of the box's memory and core;
it takes the memory's rate, the storage's and the delay for the research's, which here moves the division of the layers
a little at the most. The layout is the fastest of those with the fewest stages that fit, by the nodes a stage.
"""

import functools
import statistics as st
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from formulas.facts import Spec

from . import facts, link, log, memory, replay, resumed, stored_shards, survival, token_time


@dataclass(frozen=True)
class Model:
    layers: int
    dense_layers: int  # the first ones, with no experts
    hidden: int
    heads: int
    query_latent: int
    kv_latent: int
    head_dim: int  # of a head's query that takes no position, and of its value
    head_rope_dim: int
    dense_ffn: int
    expert_ffn: int
    experts: int
    experts_per_token: int
    shared_experts: int
    vocab: int

    def attention(self) -> int:
        q = self.hidden * self.query_latent + self.query_latent * self.heads * (self.head_dim + self.head_rope_dim)
        kv = self.hidden * (self.kv_latent + self.head_rope_dim) + self.kv_latent * self.heads * 2 * self.head_dim
        return q + kv + self.heads * self.head_dim * self.hidden

    def layer(self, i: int) -> tuple[int, int]:
        """parameters of a layer: (all but the routed experts, the routed experts)"""
        if i < self.dense_layers:
            return self.attention() + 3 * self.hidden * self.dense_ffn, 0
        expert = 3 * self.hidden * self.expert_ffn
        beside = self.attention() + self.shared_experts * expert + self.hidden * self.experts
        return beside, self.experts * expert

    def parameters(self) -> int:
        return sum(map(sum, map(self.layer, range(self.layers)))) + 2 * self.vocab * self.hidden


MODEL = Model(61, 3, 7168, 128, 1536, 512, 128, 64, 18432, 2048, 256, 8, 1, 129280)
BYTES_A_PARAMETER = 0.6  # 4 bits and what goes with them: a file of about 400 GB
N_CTX, CHUNK = 2048, 8


@dataclass(frozen=True)
class Box:
    memory_mib: float = 3072
    memory_gbs: float = 4  # what a core reads of its memory a second
    core: float = 2  # so many times the research's
    storage_mbs: float = 100
    storage_ms: float = 0.1
    storage_gb: float = 128


BOX = Box()


def device(box: Box) -> tuple[tuple[str, Any], ...]:
    """as facts.device() has it: the research's network"""
    d = dict(facts.device())
    into, out, ps, instructions = d["core"]
    d["core"] = (round(into / box.core), round(out / box.core), round(ps / box.core), int(instructions))
    d |= dict(storage_mbs=box.storage_mbs, storage_ms=box.storage_ms, storage_gb=box.storage_gb, memory=box.memory_mib)
    return tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in d.items())


def words_of(path: Path) -> list[list[str]]:
    """the words of each line of a file that says anything"""
    return [w for line in path.read_text().splitlines() if (w := line.split("#")[0].split())]


def model_data(model: Model, P: int, S: int) -> str:
    """the planning's data (planning/model_data.h)"""
    size, vector = lambda n: round(n * BYTES_A_PARAMETER), model.hidden * 4
    ours = words_of(facts.RESEARCH.data)
    alone = {w[0]: int(w[1]) for w in ours if len(w) == 2 and w[0] not in ("layers", "graph_tables", "ple_layers")}
    longer = vector / alone["sum_token"]
    vectors = "sum_token sum_most_token partial_most_token hand_token handoff_token embd_token rows_embd".split()
    alone |= dict(P=P, S=S, n_ctx=N_CTX, tokens=CHUNK, allreduces_layer=2, sums_token=2 * vector)
    alone |= dict.fromkeys(vectors, vector) | dict(rows_raw_embd=size(model.hidden))
    alone |= dict(embd_table=size(model.vocab * model.hidden), ple_table=0)  # it has the one table
    alone |= dict.fromkeys(("ple_sum_token", "rows_ple", "rows_raw_ple", "rows_ids_ple"), 0)
    layer = next(w for w in ours if w[:2] == ["layer", "3"])  # with attention, as every layer here
    load = " ".join(layer[9:11])
    head = size(model.vocab * model.hidden / S)
    text = [f"{k} {v}" for k, v in alone.items()] + ["ple_layers"]
    text += [f"head_rows {head} 0 {head} 0 0 0 0 {load}", "head_mix 0 0 0 0 0 0 0 0 0", f"layers {model.layers}"]
    kv_position = (model.kv_latent + model.head_rope_dim) * 2  # a snapshot has the positions filled, and nothing else
    for i in range(model.layers):
        beside, experts = (size(n / P) for n in model.layer(i))
        read = beside + round(experts * model.experts_per_token / model.experts)
        text.append(
            f"layer {i} {beside + experts} {experts} {read} {N_CTX * kv_position} 0 {kv_position} 1 {load}"
            + f" 0 {vector}" * 2
        )
    text.append("graph_tables 1")
    scaled = lambda words: " ".join(str(round(int(x) * longer)) for x in words)
    for w in ours:
        if w[0] == "graph_table":
            text.append(f"graph_table {w[1]} {scaled(w[2:3])} {w[3]} {w[4]}")
        elif w[0] == "shape":
            text.append(" ".join(w))
        elif w[0] == "step":
            text.append(f"{' '.join(w[:5])} {scaled(w[5:])}")
        elif w[0] == "graphs" and w[5] == "3":
            text += [f"{' '.join(w[:5])} {i} {scaled(w[6:])}" for i in range(model.layers)]
    return "\n".join(text) + "\n"


def work() -> list[str]:
    """the protocol's work an input, as the research's profile counted it"""
    return [" ".join(w) for w in words_of(facts.RESEARCH.profile) if w[0].startswith("work_")]


def profile(model: Model, box: Box, stages: list[dict[str, float]], P: int) -> str:
    """the layout's profile, by the stages as the plan divided them"""
    ours, vector, G = facts.profile(), model.hidden * 4, len(stages)
    share = lambda item: st.mean(a / b for a, b in zip(ours[item], ours["stage_ms"], strict=True))
    row = round(model.hidden * BYTES_A_PARAMETER)
    head_bytes = round(model.vocab * model.hidden * BYTES_A_PARAMETER / (G * P))
    ms = [(s["read"] - head_bytes) / box.memory_gbs / 1e6 for s in stages]
    listed = lambda v: ",".join(f"{x:.3f}" for x in v)
    own = [2 * int(s["last"] - s["first"] + 1) - (g < G - 1) for g, s in enumerate(stages)]  # but the handoff's
    text = [f"stages {G}"] + [f"allreduce {g} 0 {vector}" for g, n in enumerate(own) for _ in range(n)]
    text += [
        f"stage_ms {listed(ms)}",
        f"stage_ops_ms {listed(x * share('stage_ops_ms') for x in ms)}",
        f"stage_token_ms {listed(x * share('stage_token_ms') for x in ms)}",
        f"stage_tail_ms {listed([0.0] * G)}",
        f"head_ms {head_bytes / box.memory_gbs / 1e6:.3f}",
        *(f"{name} {vector}" for name in ("handed_bytes", "partial_bytes", "head_in_bytes")),
        f"shard_mb {max(s['weights'] for s in stages) / 1e6:.3f}",
        f"tables_mb {max(s['tables'] for s in stages) / 1e6:.3f}",
        f"rows_embd 1\nrow_embd_bytes {row}\nrows_ple 0\nrow_ple_bytes 0",
    ]
    return "\n".join(text + work()) + "\n"


@functools.cache
def folder() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="other-spec-")


def written(name: str, text: str) -> Path:
    path = Path(folder().name) / name
    path.write_text(text)
    return path


def spec_of(P: int, G: int, model: Model = MODEL, box: Box = BOX) -> Spec | None:
    """the specification of a layout, or None: the heaviest node does not fit"""
    data = written(f"{G}x{P}-data.txt", model_data(model, P, G * P))
    bare = facts.Spec(written("work.txt", "\n".join(work()) + "\n"), data, device(box))
    with facts.using(bare):  # the plan wants no more of a profile than the work
        plan = facts.plan()
    if plan.heaviest()["peak"] > box.memory_mib * memory.MIB:
        return None
    return facts.Spec(written(f"{G}x{P}.txt", profile(model, box, plan.stages, P)), data, bare.device)


def fewest_stages(P: int, model: Model = MODEL, box: Box = BOX) -> Spec:
    """the specification with the fewest stages of P shards that fits"""
    least = max(1, int(model.parameters() * BYTES_A_PARAMETER / P / (box.memory_mib * memory.MIB)))
    return next(s for G in range(least, model.layers + 1) if (s := spec_of(P, G, model, box)))


@functools.cache
def chosen() -> Spec:
    """the fastest of them"""

    def token_s(spec: Spec) -> float:
        with facts.using(spec):
            return token_time.decode_s()

    return min(map(fewest_stages, (4, 8, 16)), key=token_s)


def say_column(k: int = 5) -> None:
    """the main quantities, of the specification reckoned for: k nodes a shard"""
    G, P, S = facts.layout()
    t, N, X = token_time.decode_s(), S * k, S * k * 3 // 4
    facts.say("layout", f"{G}x{P}", "stages, shards a stage")
    facts.say("nodes_least", S, "a shard each")
    facts.say("nodes", N, f"{k} a shard, below")
    facts.say("shard_gb", f"{link.shard_bytes() / 1e9:.2f}", "a shard's weights, the heaviest")
    facts.say("token_s", f"{t:.1f}", "a token, every optimization on")
    items = token_time.by_item(token_time.token(token_time.target(), token_time.NAMES))
    d = dict(zip(token_time.ITEMS, items, strict=True))
    facts.say("token_way_s", f"{d['way']:.1f}", "... of it on the way")
    facts.say("token_compute_s", f"{d['compute']:.1f}", "... of it compute")
    facts.say("tokens_2048_h", f"{2048 * t / 3600:.1f}", "hours of 2048 tokens, the prompt aside")
    peak = facts.plan(k=k).heaviest()["peak"] / memory.MIB
    facts.say("peak_mib", f"{peak:.0f}", f"the heaviest node, of {facts.device()['memory']:.0f}")
    facts.say("log_2048_gb", f"{2048 * sum(log.inputs(1) + log.produced(1)) / 1e9:.2f}", "a longest request's log")
    facts.say("most_killed", f"{survival.most_killed(N, S, 8) / N * 100:.1f}%", "for 99% to finish, 8 stored or more")
    facts.say("pull_one_min", f"{link.pull_s(1) / 60:.0f}", "minutes: a shard pulled of one node")
    facts.say("pull_five_min", f"{link.pull_s(5) / 60:.1f}", "... of five or more")
    facts.say("read_shard_s", f"{link.load_s():.0f}", "a shard read of the storage")
    facts.say("replay_ms", f"{replay.mean_step_s() * 1e3:.0f}", "a step replayed")
    for c in (8, 16, 32):
        facts.say(f"c{c}_stored_gb", f"{sum(stored_shards.fullest(c)) / 1e9:.0f}", "the fullest storage")
        weights, tables, _ = stored_shards.handed_out(N, c)
        facts.say(f"c{c}_handed_out_tb", f"{(weights + tables) / 1e12:.1f}", "handed out")
        none = survival.none_pulled(N, S, c, X)
        facts.say(f"c{c}_none_pulled", f"{none * 100:.0f}%", "three quarters killed: no pull")
        _, times = stored_shards.pulls(k, X, c)
        facts.say(f"c{c}_pull_min", f"{times[0] / 60:.1f}", "minutes: the slowest pull, median")
    for n in (100, 1000):
        after, lost, _ = zip(*resumed.drawn(k, 0.75, n), strict=True)
        facts.say(f"stop_{n}_min", f"{st.median(lost) / 60:.0f}", f"minutes from the loss to the next token, {n} on")
        facts.say(f"after_ready_{n}_s", f"{st.median(after):.0f}", "... of it, from the last weights in")


def main() -> None:
    facts.print_heading(f"a model of {MODEL.parameters() / 1e9:.0f} billion parameters on boxes of 4 GB; no run of it")
    facts.say("parameters_b", f"{MODEL.parameters() / 1e9:.0f}", "billions")
    facts.say("model_gb", f"{MODEL.parameters() * BYTES_A_PARAMETER / 1e9:.0f}", "its weights")
    for P in (4, 8, 16):
        with facts.using(fewest_stages(P)):
            G, _, S = facts.layout()
            peak = facts.plan().heaviest()["peak"] / memory.MIB
            facts.say(f"by_{P}", f"{G}x{P},{S},{token_time.decode_s():.1f}s,{peak:.0f}MiB", "shards, a token, peak")
    with facts.using(chosen()):
        say_column()


if __name__ == "__main__":
    main()
