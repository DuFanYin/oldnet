// How long a step takes on a layout: what a stage reads and computes, what it waits at its all-reduces, and the way to
// the next stage. Three things follow from it: the conditions that the chosen numbers are held against
// (planning/numbers.h), whether a family of the model's weights is worth splitting, and which layout is the fastest.
#pragma once
#include <cstdint>

#include "common/indexed_vector.h"
#include "device/devices.h"
#include "device/network.h"
#include "planning/model_data.h"
#include "planning/numbers.h"
#include "planning/speeds.h"
#include "protocol/base/layout.h"
#include "protocol/base/settings.h"

namespace planning {

// What a model asks of the nodes of a layout, by stage. A plan makes it from the model's data (demands_of), a
// simulation from its profile (simulator/run/build.cpp).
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

// One step on a stage, computed in compute_s. duration_s: compute_s, the stage's all-reduces and its handoff on the
// link, and the ask that starts the step (one way and a tick). uplink_bytes: what the step puts on a node's uplink
// (protocol::step_uplink_bytes).
struct StageStep {
	double duration_s = 0, uplink_bytes = 0;
};
StageStep stage_step(const protocol::ModelShape &shape, int stage, double compute_s, int token_count, int P,
	const device::NetworkSpec &network, const protocol::Settings &settings);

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
