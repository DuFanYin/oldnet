// The protocol's own work on a device when SimulationEnvironment::counters counts it: from each input to the protocol
// until it returns, by its kind (Input; a call: the compute's and the storage's answers), but what the protocol asks of
// the simulation meanwhile (sending, the compute side, the storage, the log), which is charged its own way.
// InProtocol around the protocol's code, Outside around the simulation's it calls.
#pragma once
#include <cstdint>

#include "device/clock.h"
#include "simulator/node/environment.h"

namespace simulator {

struct WorkMeter {
	// the kinds of a protocol's inputs (piece, bulk: a message that is a piece alone, of a value a request's steps take or
	// of a shard's weights or a stage's tables, ModelOnLayout::carries; link: the call its node asks for its link up,
	// Machine's link_wanted; noted: a storage's answer the protocol only notes, deciding nothing on it, as a log's value
	// written, where a call settles)
	enum class Input : uint8_t { message, piece, bulk, tick, call, link, noted };
	static constexpr int inputs = 7;

	explicit WorkMeter(const SimulationEnvironment &env) : env(env) {}
	struct Work {
		uint64_t instructions = 0, cycles = 0, inputs = 0;
		uint64_t given = 0;	// the pieces sent in them, each alone in its datagram
		uint64_t most = 0;	// one input's instructions at the most
	};
	Work work[inputs];	// by Input
	// ... and how an input's instructions spread: by Input, then by the octave (the inputs of 2^b instructions up to
	// twice that; none under bucket 0's), how many inputs and their instructions. An average says nothing of a kind
	// whose inputs are of two sorts, one tens of times the other
	static constexpr int octaves = 40;
	uint64_t spread[inputs][octaves][2] = {};
	uint64_t charged_work = 0;	// what its core was charged for that work, ns: each input its kind's average (ProtocolWork)
	uint64_t input_from = 0;	// the input being counted: its kind's instructions when it began
	void gave_bulk()		// a piece sent, in the input being counted if any
	{
		if (inside > 0)
			work[(size_t)counting].given++;
	}
	class InProtocol {
	public:
		InProtocol(WorkMeter &m, Input kind);
		~InProtocol();

	private:
		WorkMeter &m;
		Input kind;
	};
	class Outside {
	public:
		explicit Outside(WorkMeter &m);
		~Outside();

	private:
		WorkMeter &m;
	};

private:
	const SimulationEnvironment &env;
	device::ThreadCounters::Reading mark;	// the counters when the protocol's work was last counted to
	Input counting = Input::call;		// the input whose work is being counted
	int inside = 0, outside = 0;		// InProtocol and Outside open
	void count_to();			// its work since mark, to the input's
};

}	// namespace simulator
