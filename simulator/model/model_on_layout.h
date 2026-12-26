// The made-up model on a run's layout: the shape its nodes and its requesters are given it in and the group's identity;
// a step's all-reduces and stretches of compute, what a stage hands on, a KV cache's bytes. Of a run's facts, which it
// reads and does not hold.
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"
#include "simulator/model/fake_model.h"

namespace simulator {

struct ModelOnLayout {
	// std::invalid_argument: a profile of other stages than the layout's
	ModelOnLayout(const protocol::Layout &layout, const protocol::Settings &set, const FakeModel &fake);
	ModelOnLayout(const ModelOnLayout &) = delete;
	ModelOnLayout &operator=(const ModelOnLayout &) = delete;
	const protocol::Layout &layout;
	const protocol::Settings &set;
	const FakeModel &fake;

	// With several shards a stage, its all-reduces; the handoff: a stage before the last hands its last all-reduce to
	// the next stage, which waits for its sum first
	bool tensor_parallel() const { return layout.P > 1 && (!fake.stage_allreduces.empty() || fake.allreduces > 0); }
	bool hands_off(int g) const { return tensor_parallel() && g < layout.G - 1; }
	bool hands_in(int g) const { return g > 0 && hands_off(g - 1); }
	// ... as its nodes and its requesters are given it: by stage, the all-reduces a step waits at and the handoff's, the
	// tokens before a step's its rows are of, a shard's weights
	protocol::ModelShape shape;
	uint32_t group = 0;	// the group's identity, what its datagrams begin with
	int own_allreduces(int g) const { return (int)shape.stages[(size_t)g].allreduces.size(); }
	size_t handed_bytes() const { return tensor_parallel() ? fake.handed_bytes : fake.hidden_bytes; }
	int n_allreduces(int shard, bool final) const;		// its own, the head's included
	double stretch_ns(int g, int T) const;			// a stretch of compute of a step of T tokens on stage g
	double tail_ns(int g, int T) const;			// ... of its last two, about the handoff, what comes after what it hands on
	bool bulk(const std::vector<char> &datagram) const { return protocol::begins_bulk(datagram, group); }
	size_t kv_cache_bytes(int g, int32_t n_past) const;	// of a shard of stage g
	size_t kv_cache_most(int32_t n_past) const;		// ... of the heaviest stage's
	size_t checkpoint_most() const { return kv_cache_most(set.n_ctx) + 4 * (size_t)set.n_ctx; }	// a KV cache of every position (Settings::n_ctx), and its tokens (the last stage's)
};

}	// namespace simulator
