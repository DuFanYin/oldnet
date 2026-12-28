#include "experiments/llama/model_check/step_times.h"

#include <print>

namespace experiments {

void MeanStepTimes::add(const model::StepTimes &times)
{
	build_ms_ += times.build_ns / 1e6;
	compute_ms_ += times.compute_ns / 1e6;
	wait_ms_ += times.wait_ns / 1e6;
	graphs_ += times.graphs;
	step_count_++;
}

void MeanStepTimes::print(const std::string &whose) const
{
	const double n = (double)step_count_;
	std::println(
		"{}, per step: {:.0f} graphs, build {:.2f} ms, compute {:.2f} ms, waiting for the others {:.2f} ms",
		whose, graphs_ / n, build_ms_ / n, compute_ms_ / n, wait_ms_ / n);
}

}  // namespace experiments
