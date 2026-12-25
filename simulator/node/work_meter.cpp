#include "simulator/node/work_meter.h"

#include <algorithm>
#include <bit>

namespace simulator {

void WorkMeter::count_to()
{
	const device::ThreadCounters::Reading r = env.counters->read();
	work[(size_t)counting].instructions += r.instructions - mark.instructions;
	work[(size_t)counting].cycles += r.cycles - mark.cycles;
}

WorkMeter::InProtocol::InProtocol(WorkMeter &m_, Input kind_) : m(m_), kind(kind_)
{
	if (!m.env.counters || m.inside++ > 0)
		return;
	m.counting = kind;
	m.work[(size_t)kind].inputs++;
	m.input_from = m.work[(size_t)kind].instructions;
	m.mark = m.env.counters->read();
}

WorkMeter::InProtocol::~InProtocol()
{
	if (!m.env.counters || --m.inside > 0)
		return;
	m.count_to();
	Work &k = m.work[(size_t)m.counting];
	const uint64_t n = k.instructions - m.input_from;
	k.most = std::max(k.most, n);
	uint64_t *s = m.spread[(size_t)m.counting][std::min(std::bit_width(n), octaves) - (n > 0)];
	s[0]++;
	s[1] += n;
}

WorkMeter::Outside::Outside(WorkMeter &m_) : m(m_)
{
	if (m.env.counters && m.inside > 0 && m.outside++ == 0)
		m.count_to();
}

WorkMeter::Outside::~Outside()
{
	if (m.env.counters && m.inside > 0 && --m.outside == 0)
		m.mark = m.env.counters->read();
}

}	// namespace simulator
