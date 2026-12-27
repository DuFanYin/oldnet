// The made-up model on a run's layout: the shape its nodes and its requesters are given it in and the group's identity;
// a step's all-reduces and stretches of compute, what a stage hands on. Of a run's facts, which it
// reads and does not hold.
#pragma once
#include <cstdint>
#include <optional>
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
	// a stretch of compute of a step of T tokens on stage g, on a device so much slower than the nominal one; and of its last
	// two, about the handoff, what comes after what it hands on (the same part of the step on every device)
	double stretch_ns(int g, int T, const device::Slower &slower = {}) const;
	double tail_ns(int g, int T, const device::Slower &slower = {}) const;
	// What a datagram is, as a device's work on it is charged: one that says something; or a piece alone, of a shard's
	// weights or a stage's tables (bulk: put in its place, and little more), or of any other value (piece: of what a
	// request's steps take, which its node goes on with once it is whole)
	enum class Carries : uint8_t { says, piece, bulk };
	Carries carries(const std::vector<char> &datagram) const
	{
		const std::optional<protocol::Kind> k = protocol::piece_kind(datagram, group);
		return !k ? Carries::says : *k == protocol::Kind::weights || *k == protocol::Kind::tables ? Carries::bulk : Carries::piece;
	}
};

}	// namespace simulator
