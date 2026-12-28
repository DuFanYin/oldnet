// Tests of the made-up model on a layout (simulator/model/model_on_layout.h): a profile gives each stage its own times
// and values; one with a number that is not valid, or with another number of stages than the layout, is refused.
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include <vector>

#include "simulator/run/build.h"
#include "tests/check.h"

using namespace protocol;
using namespace simulator;

// From the profile, each stage has its own all-reduces and its own time for a step. That time is the read of the
// weights and the ops, spread evenly over the step's stretches: one before each all-reduce, the handoff's included, and
// one more.
TEST(model_on_layout_takes_each_stages_times_and_values_from_the_profile)
{
	const std::string path =
		(std::filesystem::temp_directory_path() / std::format("profile-{}", getpid())).string();
	std::ofstream(path)
		<< "stages 2\nallreduce 0 0 8192\nallreduce 0 512 32\nallreduce 1 0 100 # the last stage's\n"
		   "stage_ms 100,80\nstage_ops_ms 10,5\nstage_token_ms 8,7\nshard_mb 105.5\n";
	SimulateOptions options;
	options.G = 2, options.P = 2;
	read_model_profile(options.config.model, path);
	std::filesystem::remove(path);
	const auto sim = build(options, 1);
	const ModelOnLayout &model = sim->env.model;
	const auto near = [](double a, double b) { return std::abs(a - b) < 1e-3; };
	CHECK(model.shape.stages[0].allreduces == (std::vector<AllreduceBytes>{ { 0, 8192 }, { 512, 32 } }) &&
		model.shape.stages[1].allreduces == (std::vector<AllreduceBytes>{ { 0, 100 } }));
	CHECK(model.hands_off_last_sum(0) && !model.hands_off_last_sum(1) &&
		model.shape.stages[0].weights_bytes == 105500000);
	CHECK(near(model.compute_stretch_ns(0, 1) * 4, 110e6) && near(model.compute_stretch_ns(1, 1) * 2, 85e6) &&
		near(model.compute_stretch_ns(0, 3) * 4, 126e6));
}

// The stretches of a step take the time of the step together, however many shards a stage has. With one, a step has no
// all-reduce and is one stretch.
TEST(model_on_layout_divides_the_time_of_a_step_among_its_stretches)
{
	for (const int P : { 1, 2, 4 }) {
		SimulateOptions options;
		options.G = 3, options.P = P;
		const auto sim = build(options, 1);
		const ModelOnLayout &model = sim->env.model;
		for (int stage = 0; stage < options.G; stage++) {
			CHECK(model.compute_stretch_count(stage) == (P == 1 ? 1 : 3));
			const double step_ns = model.compute_stretch_ns(stage, 1) * model.compute_stretch_count(stage);
			CHECK(std::abs(step_ns - 260e6) < 1, std::format("{} shards a stage: {} ns", P, step_ns));
		}
	}
}

// The whole text of a number must be a number that its field can hold.
TEST(model_on_layout_refuses_a_profile_with_an_invalid_number)
{
	const std::string path =
		(std::filesystem::temp_directory_path() / std::format("no-number-{}", getpid())).string();
	const auto read = [&](const std::string &line) {
		std::ofstream(path) << "stages 2\n" << line << "\n";
		FakeModel model;
		read_model_profile(model, path);
		return model;
	};
	const std::vector<std::string> refused = {
		"step_ms 12x",
		"step_ms x",
		"step_ms nan",
		"vocab 12.5",
		"vocab 7x",
		"hidden_bytes 8k",
		"hidden_bytes -1",
		"stage_ms 1,2x",
		"stage_ms 1,,2",
		"stage_ms 1,2,",
		"stages 2x",
		"stages -1",
		"allreduce 0x 0 8",
		"allreduce 0 512b 32",
		"allreduce 0 0 8k",
	};
	for (const std::string &line : refused)
		CHECK_THROWS(read(line), std::invalid_argument);

	CHECK(read("step_ms 97.009").step_ms == 97.009);
	CHECK(read("step_ms 12").step_ms == 12);
	CHECK(read("vocab 248320").vocab_size == 248320);
	CHECK(read("stage_ms 16.0,15.8,0").stage_read_ms == (std::vector<double>{ 16.0, 15.8, 0 }));
	CHECK(read("allreduce 1 512 32").stage_allreduces[1] == (std::vector<AllreduceBytes>{ { 512, 32 } }));
	std::filesystem::remove(path);
}

TEST(model_on_layout_refuses_a_profile_of_another_number_of_stages)
{
	SimulateOptions options;
	options.G = 3;
	options.P = 2;
	options.config.model.stage_read_ms = { 260, 250, 270 };
	CHECK(build(options, 1)->env.model.compute_stretch_ns(1, 1) <
		build(options, 1)->env.model.compute_stretch_ns(2, 1));
	options.G = 2;
	CHECK_THROWS(build(options, 1), std::invalid_argument);

	// Each list of times by stage alone.
	for (std::vector<double> FakeModel::*const times : { &FakeModel::stage_read_ms, &FakeModel::stage_ops_ms,
		     &FakeModel::stage_token_ms, &FakeModel::stage_after_output_ms }) {
		options.config.model = {};
		options.config.model.*times = { 5, 5 };
		CHECK(build(options, 1) != nullptr);
		options.config.model.*times = { 5, 5, 5 };
		CHECK_THROWS(build(options, 1), std::invalid_argument);
		options.config.model.*times = { 5 };
		CHECK_THROWS(build(options, 1), std::invalid_argument);
	}
}
