#include "simulator/node/work_meter.h"

#include <algorithm>
#include <bit>

namespace simulator {

void WorkMeter::count_until_now()
{
	const device::ThreadCounters::Reading now = env_.counters->read();
	of(counting_).instructions += now.instructions - mark_.instructions;
	of(counting_).cycles += now.cycles - mark_.cycles;
}

WorkMeter::ProtocolSection::ProtocolSection(WorkMeter &meter, Input kind)
	: meter_(meter)
{
	if (!meter_.env_.counters || meter_.protocol_depth_++ > 0)
		return;
	meter_.counting_ = kind;
	meter_.of(kind).input_count++;
	meter_.instructions_before_input_ = meter_.of(kind).instructions;
	meter_.mark_ = meter_.env_.counters->read();
}

WorkMeter::ProtocolSection::~ProtocolSection()
{
	if (!meter_.env_.counters || --meter_.protocol_depth_ > 0)
		return;
	meter_.count_until_now();
	WorkTotals &work_of_kind = meter_.of(meter_.counting_);
	const uint64_t instructions = work_of_kind.instructions - meter_.instructions_before_input_;
	work_of_kind.max_instructions = std::max(work_of_kind.max_instructions, instructions);
	const int octave = instructions > 0 ? std::min(std::bit_width(instructions), octave_count) - 1 : 0;
	Octave &counted = meter_.work_by_octave[(size_t)meter_.counting_][octave];
	counted.input_count++;
	counted.instructions += instructions;
}

WorkMeter::OutsideSection::OutsideSection(WorkMeter &meter)
	: meter_(meter)
{
	if (meter_.env_.counters && meter_.protocol_depth_ > 0 && meter_.outside_depth_++ == 0)
		meter_.count_until_now();
}

WorkMeter::OutsideSection::~OutsideSection()
{
	if (meter_.env_.counters && meter_.protocol_depth_ > 0 && --meter_.outside_depth_ == 0)
		meter_.mark_ = meter_.env_.counters->read();
}

}  // namespace simulator
