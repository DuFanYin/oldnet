// Measures the protocol's own work on a device, by kind of input, if SimulationEnvironment::counters is set. A
// ProtocolSection goes around the protocol's code on an input. An OutsideSection goes around the simulation's code that
// the protocol calls meanwhile (sending, the compute side, the storage), which does not count.
#pragma once
#include <cstdint>

#include "device/clock.h"
#include "simulator/node/environment.h"

namespace simulator {

struct WorkMeter {
	// message, piece, bulk_piece: a datagram, by what it carries (ModelOnLayout::content_of). answer: from the
	// compute side or the storage. noted_answer: from the storage, one that the node only notes, such as a value
	// written. link: the call that the node asks for its uplink (Node::next_link_wakeup_at).
	enum class Input : uint8_t { message, piece, bulk_piece, tick, answer, link, noted_answer };
	static constexpr int input_kind_count = 7;

	explicit WorkMeter(const SimulationEnvironment &env)
		: env_(env)
	{
	}
	struct WorkTotals {
		uint64_t instructions = 0, cycles = 0, input_count = 0;
		uint64_t sent_piece_count = 0;  // pieces sent during these inputs
		uint64_t max_instructions = 0;  // of one input
	};
	WorkTotals work[input_kind_count];  // by Input
	// How the inputs' instructions spread, by Input and then by octave: octave b has the inputs of 2^b to 2^(b + 1)
	// instructions, octave 0 also those of none, the last one also all larger ones.
	static constexpr int octave_count = 40;
	struct Octave {
		uint64_t input_count = 0, instructions = 0;
	};
	Octave work_by_octave[input_kind_count][octave_count];
	uint64_t charged_ns = 0;  // what the core was charged for this work (InputInstructions)
	// Counts a piece only if it was sent during an input.
	void record_piece_sent()
	{
		if (protocol_depth_ > 0)
			of(counting_).sent_piece_count++;
	}
	class ProtocolSection {
	public:
		ProtocolSection(WorkMeter &meter, Input kind);
		~ProtocolSection();

	private:
		WorkMeter &meter_;
	};
	class OutsideSection {
	public:
		explicit OutsideSection(WorkMeter &meter);
		~OutsideSection();

	private:
		WorkMeter &meter_;
	};

private:
	const SimulationEnvironment &env_;
	device::ThreadCounters::Reading mark_;        // up to here the work is counted
	Input counting_ = Input::answer;              // the kind of the input being counted
	uint64_t instructions_before_input_ = 0;      // the instructions of its kind when it began
	int protocol_depth_ = 0, outside_depth_ = 0;  // how many of each section are open
	WorkTotals &of(Input kind) { return work[(size_t)kind]; }
	void count_until_now();  // the work since mark_
};

}  // namespace simulator
