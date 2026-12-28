// What a node's steps took, as the mean of a step.
#pragma once
#include <cstddef>
#include <string>

#include "model/run/runner.h"

namespace experiments {

class MeanStepTimes {
public:
	void add(const model::StepTimes &times);
	// One line, after `whose`.
	void print(const std::string &whose) const;

private:
	double graphs_ = 0, build_ms_ = 0, compute_ms_ = 0, wait_ms_ = 0;
	size_t step_count_ = 0;
};

}  // namespace experiments
