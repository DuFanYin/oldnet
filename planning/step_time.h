// How long a step takes on a layout: what a stage reads and computes, what it waits at its all-reduces, and the way to
// the next stage; and how long it takes when it is replayed. Three things follow from the first: the conditions that
// the chosen numbers are held against (planning/numbers.h), whether a family of the model's weights is worth splitting,
// and which layout is the fastest.
#pragma once
#include <cstdint>

#include "common/indexed_vector.h"
#include "device/devices.h"
#include "device/network.h"
#include "planning/model_data.h"
#include "planning/numbers.h"
#include "planning/speeds.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace planning {

// What a model asks of the nodes of a layout, by stage. A plan makes it from the model's data (demands_of), a
// simulation from its profile (simulator/run/run_facts.cpp).
struct Demands {
	protocol::ModelShape shape;  // the bytes that stages exchange and store
	// Seconds that a step of one token takes on the nominal device: reading memory, and computing beyond that.
	// ops_s is empty in a plan, which does not reckon it.
	common::IndexedVector<double> reads_s, ops_s;
};

// From a model's data. first: each stage's first layer, then the number of layers. memory_gbs: the memory's bandwidth,
// GB/s. A step takes as long as its node reads memory for one token.
Demands demands_of(const ModelData &data, const protocol::Layout &layout, const common::IndexedVector<int> &first,
	double memory_gbs);

// With snapshots a node keeps the logs of the stages that it stores shards of (protocol::Snapshots): how many besides
// its own, and the bytes it takes for one of a step of one token. The output between the two its own log has.
int stages_kept_beside(const protocol::Layout &layout, int node);
uint64_t kept_log_bytes(const protocol::ModelShape &shape, int stage);

// One step on a stage, computed in compute_s. duration_s: compute_s, the stage's all-reduces and its handoff on the
// link, and the ask that starts the step (one way and a tick). uplink_bytes: what the step puts on a node's uplink
// (protocol::step_uplink_bytes).
struct StageStep {
	double duration_s = 0, uplink_bytes = 0;
};
StageStep stage_step(const protocol::ModelShape &shape, int stage, double compute_s, int token_count, int P,
	const device::NetworkSpec &network, const protocol::Settings &settings);

// What a node's core spends on the protocol while it computes.
struct ProtocolWork {
	uint64_t answer_instructions = 0;  // an answer of the compute side or the storage
	uint64_t tick_instructions = 0;
	double answer_delay_s = 0;  // on average, until an answer of the compute side reaches the protocol
	uint64_t piece_instructions = 0, sent_piece_instructions = 0;  // a piece of a step's value taken in; one sent
};

// A step replayed: made again on the node alone, from its log. compute_s: the stage's compute of it, on the last stage
// with the shard's rows of the head. The protocol is called as each stretch of compute ends and as each value of the
// step is read. The compute has what the ticks leave of the core, and the asks of the other P - 1 nodes of the stage
// for what this one has yet to make. The storage is taken to keep up.
double replay_step_s(const protocol::ModelShape &shape, int stage, int P, double compute_s,
	const device::CoreCosts &core, const ProtocolWork &work, const protocol::Settings &settings);

// What the answers of the compute side and of the storage take of a node's core in a step that makes a token, and in
// its replay.
struct StepCallsCore {
	double step_s = 0, replay_s = 0;
};
StepCallsCore step_calls_core(
	const protocol::ModelShape &shape, int stage, const device::CoreCosts &core, const ProtocolWork &work);

// What a step's pieces take of a node's core, one node of a shard giving to one of another: without the head's values
// and the parities. taken_s: of its all-reduces, and of the stage before's output and handoff. given_in_stage_s: for
// its all-reduces. given_on_s: its own output and handoff given, both rounds of a handoff counted with its giver.
struct StepPiecesCore {
	double taken_s = 0, given_in_stage_s = 0, given_on_s = 0;
};
StepPiecesCore step_pieces_core(const protocol::Graph &graph, int stage, int token_count, const device::CoreCosts &core,
	const ProtocolWork &work);

// What the values of a step take of a node's core, one node of a shard giving to one of another, besides their pieces:
// each is asked for once and answered. taken_s: of its all-reduces, and of the stage before's output and handoff, with
// a parity for every max_parity_group of their pieces (0: none). given_in_stage_s: for its all-reduces. given_on_s: for
// its own output and handoff. head_taken_s, head_given_s: for the head of a step that makes a token, by a node that
// takes part in it, and by all those together that give to it, with the pieces of its values. Every shard takes the
// head's input of the last stage, whose nodes take a partial sum of every other shard. No producer keeps an ask for one
// of those, so it goes out head_asks times until the sum is there.
struct StepAsksCore {
	double taken_s = 0, given_in_stage_s = 0, given_on_s = 0;
	double head_taken_s = 0, head_given_s = 0;
};
StepAsksCore step_asks_core(const protocol::Graph &graph, int stage, int token_count, const device::CoreCosts &core,
	const ProtocolWork &work, int max_parity_group, int head_asks);

// The conditions that the ranges of the chosen numbers follow from (planning/numbers.h). A step and a load are those of
// the slowest stage on the slowest kind of device among the nodes.
Conditions conditions(const Demands &demands, const protocol::Layout &layout, const device::NetworkSpec &network,
	const protocol::Settings &settings, const device::Devices &devices);

// How long a decode step takes through all the stages, ms. read_bytes: by stage, what a node reads in it, its rows of
// the output head included.
// - Each stage reads, and waits at its all-reduces.
// - Each stage but the last puts its output on its uplink. Then the output travels one way. Where the handoff is an
//   all-reduce of the two stages, the next stage waits at that instead of the one way.
// - The head takes three one-way delays: its input goes to every shard, each shard's best token to the stage that takes
//   the next step, and the token to the first stage.
double decode_step_ms(const protocol::ModelShape &shape, int P, const common::IndexedVector<uint64_t> &read_bytes,
	const Speeds &speeds);

// Whether a decode step over P nodes a stage is faster with a family of weights split: what a node reads less takes its
// memory longer than the step then waits more at all-reduces.
bool is_split_faster(const SplitEffect &effect, int P, const Speeds &speeds);

}  // namespace planning
