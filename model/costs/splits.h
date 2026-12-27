// Which weights of a split layer are split (model/shard.h, Splits), by the network's cost rule (device/network.h):
// a family is split where the read it saves a node takes longer than the all-reduces it adds. Every node chooses
// alike, of the model, the nodes a layer, the network's spec and the memory's bandwidth alone.
#pragma once
#include "device/network.h"
#include "model/gguf_model.h"
#include "model/shard.h"
#include "model/step/stage_plan.h"
#include "planning/speeds.h"

namespace model {

using planning::Speeds;

// The time a step of T tokens of a stage of P nodes a layer waits at an all-reduce (AllreduceSpec,
// model/step/stage_plan.h) on its busiest node, whole or in slices as the protocol sends it (planning/speeds.h, of its
// bytes a token; handoff: the next stage adds it, StagePlan::handoff)
double allreduce_ms(const Speeds &v, int P, const AllreduceSpec &a, int T, bool handoff = false);

// Of model g split over P nodes a layer (P > 1), each family split where at a decode step (a token) its bytes less the
// largest rank's share (what a node reads less) take its memory longer than the all-reduces the stage plans of all the
// layers wait at more with it split than whole. None with P = 1.
Splits choose_splits(const GgufModel &g, int P, const Speeds &v);

}  // namespace model
