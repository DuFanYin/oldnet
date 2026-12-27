#include "simulator/model/model_on_layout.h"

#include <algorithm>
#include <format>
#include <stdexcept>

using namespace protocol;

namespace simulator {

ModelOnLayout::ModelOnLayout(const Layout &l, const Settings &s, const FakeModel &f) : layout(l), set(s), fake(f)
{
	const FakeModel &m = fake;
	for (const size_t n : { m.stage_allreduces.size(), m.stage_ms.size(), m.stage_tail_ms.size() })
		if (n != 0 && (int)n != layout.G)
			throw std::invalid_argument(std::format("the model's profile is of {} stages, the layout has {}", n, layout.G));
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
		s.handed_bytes = g + 1 < layout.G ? handed_bytes() : m.head_in_bytes;
		s.rows_history = layout.reads_tables(g) ? m.rows_history : 0;
		s.shard_bytes = (uint64_t)(m.shard_mb * 1e6);
		s.tables_bytes = layout.reads_tables(g) ? (uint64_t)(m.tables_mb * 1e6) : 0;
	}
	group = group_identity(layout, terms_of(set, shape), timing_of(set));
}

int ModelOnLayout::n_allreduces(int shard, bool final) const
{
	return own_allreduces(layout.stage(shard)) + (layout.last_stage(shard) && final && layout.S > 1 ? 1 : 0);
}

// a step is a stretch of compute before each of its all-reduces (the handoff's too) and one more, together the stage's time
// for its tokens (the test constants: allreduces + 1 stretches, whatever the layout)
double ModelOnLayout::stretch_ns(int g, int T, const device::Slower &slower) const
{
	const int n = fake.stage_allreduces.empty() ? fake.allreduces : own_allreduces(g) + (hands_off(g) ? 1 : 0);
	return fake.ms_of(g, T, slower) * 1e6 / (n + 1);
}

double ModelOnLayout::tail_ns(int g, int T, const device::Slower &slower) const
{
	if (!hands_off(g) || fake.stage_tail_ms.empty())
		return 0;
	return std::min(fake.stage_tail_ms[(size_t)g] * 1e6 * (fake.ms_of(g, T, slower) / fake.ms_of(g, T)), 2 * stretch_ns(g, T, slower));
}

}	// namespace simulator
