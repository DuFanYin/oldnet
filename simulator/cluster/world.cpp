#include "simulator/cluster/world.h"

#include <algorithm>
#include <cstdio>
#include <format>
#include <print>
#include <stdexcept>

using namespace protocol;

namespace simulator {

World::World(const Layout &l, const Settings &s, const SimulationConfig &h, uint64_t seed_)
	: layout(l), set(s), host(h), seed(seed_)
{
	const FakeModel &m = host.model;
	for (const size_t n : { m.stage_allreduces.size(), m.stage_ms.size(), m.checkpoint_bytes.size(), m.checkpoint_position_bytes.size() })
		if (n != 0 && (int)n != layout.G)
			throw std::invalid_argument(std::format("the model's profile is of {} stages, the layout has {}", n, layout.G));
	if (m.checkpoint_bytes.size() != m.checkpoint_position_bytes.size())
		throw std::invalid_argument("the model's profile: checkpoint_bytes and checkpoint_position_bytes go together");
	const size_t own = std::min(m.own_bytes, m.partial_bytes);
	shape = protocol::ModelShape(layout.G);
	for (int g = 0; g < layout.G; g++) {
		protocol::ModelShape::Stage &s = shape.stages[(size_t)g];
		if (tensor_parallel() && !m.stage_allreduces.empty())
			s.allreduces = m.stage_allreduces[(size_t)g];
		else if (tensor_parallel())
			s.allreduces.assign((size_t)(m.allreduces - (hands_off(g) ? 1 : 0)), AllreduceBytes{ own, m.partial_bytes - own });
		if (hands_off(g))
			s.handoff = AllreduceBytes{ 0, m.partial_bytes };
		s.rows_history = layout.reads_tables(g) ? m.rows_history : 0;
		s.shard_bytes = (uint64_t)(m.shard_mb * 1e6);
		s.tables_bytes = layout.reads_tables(g) ? (uint64_t)(m.tables_mb * 1e6) : 0;
	}
	group = group_identity(layout, terms_of(set, shape), timing_of(set));
}

void World::log(const std::string &line)
{
	if (line.find("WRONG") != std::string::npos)
		wrong.push_back(line);
	if (verbose)
		std::println("{:10.3f} {}", queue.now / 1e9, line);
}

void World::note(const std::string &line) const
{
	if (verbose)
		std::println("{:10.3f} simulation: {}", queue.now / 1e9, line);
}

int World::n_allreduces(int shard, bool final) const
{
	return own_allreduces(layout.stage(shard)) + (layout.last_stage(shard) && final && layout.S > 1 ? 1 : 0);
}

// a step is a stretch of compute before each of its all-reduces (the handoff's too) and one more, together the stage's time
// for its tokens (the test constants: allreduces + 1 stretches, whatever the layout)
double World::stretch_ns(int g, int T) const
{
	const int n = host.model.stage_allreduces.empty() ? host.model.allreduces : own_allreduces(g) + (hands_off(g) ? 1 : 0);
	return host.model.ms_of(g, T) * 1e6 / (n + 1);
}

double World::slowest_stretch_ns(int T) const
{
	double s = 0;
	for (int g = 0; g < layout.G; g++)
		s = std::max(s, stretch_ns(g, T));
	return s;
}

size_t World::kv_cache_bytes(int g, int32_t n_past) const
{
	const FakeModel &m = host.model;
	if (!m.tiny && !m.checkpoint_bytes.empty())
		return m.checkpoint_bytes[(size_t)g] + m.checkpoint_position_bytes[(size_t)g] * (size_t)n_past;
	return 16 + (m.tiny ? 0 : (size_t)((m.kv_cache_mb + m.kv_cache_attn_mb * n_past / m.kv_cache_pos) * 1e6));
}

size_t World::kv_cache_most(int32_t n_past) const
{
	size_t most = 0;
	for (int g = 0; g < layout.G; g++)
		most = std::max(most, kv_cache_bytes(g, n_past));
	return most;
}

}	// namespace simulator
