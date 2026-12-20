// Which weights of a split layer are split (model/shard.h, Splits), by the network's cost rule (device/network.h):
// a family is split where the read it saves a node takes longer than the all-reduces it adds. Every node chooses
// alike, of the model, the nodes a layer, the network's spec, how the values go and the memory's bandwidth alone.
#pragma once
#include "device/network.h"
#include "model/gguf_model.h"
#include "model/shard.h"
#include "model/step/stage_plan.h"

namespace model {

// What a layout's times are reckoned from: the network (its link, delay, datagrams and core), how the values go on it,
// and the device's memory's bandwidth (GB/s: bytes per ns; 0: not said, reads taken as free)
struct Speeds {
	device::NetworkSpec net;
	device::Delivery delivery;
	double gbs = 0;
};

// The time a step of T tokens of a stage of P nodes a layer waits at an all-reduce (AllreduceSpec, model/step/stage_plan.h)
// on its busiest node, whole or in slices as the protocol sends it (device/network.h, allreduce_ms_as_sent; handoff: the
// next stage adds it, StagePlan::handoff)
double allreduce_ms(const Speeds &v, int P, const AllreduceSpec &a, int T, bool handoff = false);

// The time the device's memory takes to read `bytes` bytes (0 with its bandwidth not said)
double read_ms(const Speeds &v, uint64_t bytes);

// Of model g split over P nodes a layer (P > 1), each family split where at a decode step (a token) its bytes less the
// largest rank's share (what a node reads less) take its memory longer than the all-reduces the stage plans of all the
// layers wait at more with it split than whole. None with P = 1.
Splits choose_splits(const GgufModel &g, int P, const Speeds &v);

}	// namespace model
