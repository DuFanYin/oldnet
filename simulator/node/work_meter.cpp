#include "simulator/node/work_meter.h"

#include <algorithm>

namespace simulator {

uint64_t charged_work(const InputInstructions &instructions, WorkMeter::Input kind)
{
	switch (kind) {
	case WorkMeter::Input::message:
		return instructions.message;
	case WorkMeter::Input::piece:
		return instructions.piece;
	case WorkMeter::Input::bulk_piece:
		return instructions.bulk_piece;
	case WorkMeter::Input::tick:
		return instructions.tick;
	case WorkMeter::Input::answer:
		return instructions.answer;
	case WorkMeter::Input::noted_answer:
		return instructions.noted_answer;
	case WorkMeter::Input::link:
		return 0;
	}
	return 0;
}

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
