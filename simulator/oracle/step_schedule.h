// When the steps of a request are due that are made one after another with nothing lost, on the nodes that compute now.
// A stage begins a step once it has made the one before, the step's input is there, and the log of the step
// max_unwritten_steps before it is written. The input of a prompt's chunk is there once the stage before has made it.
// A step after the prompt takes the token of the one before, which the last stage and the head make. So the first steps
// after a prompt also wait for the logs of its last chunks.
#pragma once
#include <array>
#include <cstdint>

#include "common/indexed_vector.h"
#include "protocol/serving/log.h"
#include "simulator/oracle/recovery_facts.h"

namespace simulator {

class StepSchedule {
public:
	explicit StepSchedule(int stage_count);  // no step is made yet
	// The steps through this one were made without a stop, the last just now.
	static StepSchedule after(const RecoveryFacts &facts, uint32_t request, int32_t step);
	// A catch-up through this step has just ended. Its last steps may have been made faster than their logs are
	// written: at the worst each stage has yet to write those of max_unwritten_steps.
	static StepSchedule after_catch_up(const RecoveryFacts &facts, uint32_t request, int32_t step);

	// The next step. Returns how long after the one before it the last stage is due to have made it.
	double add_step(const RecoveryFacts &facts, uint32_t request, int32_t step);

private:
	struct Stage {
		double free_at_s = 0;
		std::array<double, protocol::max_unwritten_steps> written_at_s = {};  // of the last steps, oldest first
	};
	common::IndexedVector<Stage> stages_;
	double last_made_at_s_ = 0;
};

}  // namespace simulator
