// Tests of the model on a layout (simulator/model/model_on_layout.h): a profile gives each stage its own
// times and values; one of other stages than the layout's is refused.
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

// Read of its file: each stage's all-reduces, of its own number and sizes, and its step's time, its weights' reads and its
// ops together, spread over its stretches: one before each all-reduce (the handoff's too) and one more
TEST(a_profile_gives_each_stage_its_own)
{
	const std::string path = (std::filesystem::temp_directory_path() / std::format("profile-{}", getpid())).string();
	std::ofstream(path) << "stages 2\nallreduce 0 0 8192\nallreduce 0 512 32\nallreduce 1 0 100 # the last stage's\n"
			       "stage_ms 100,80\nstage_ops_ms 10,5\nstage_token_ms 8,7\nshard_mb 105.5\n";
	SimulateOptions o;
	o.G = 2, o.P = 2;
	read_profile(o.config.model, path);
	std::filesystem::remove(path);
	const auto sim = build(o, 1);
	const ModelOnLayout &m = sim->env.model;
	const auto near = [](double a, double b) { return std::abs(a - b) < 1e-3; };
	CHECK(m.shape.stages[0].allreduces == (std::vector<AllreduceBytes>{ { 0, 8192 }, { 512, 32 } }) && m.shape.stages[1].allreduces == (std::vector<AllreduceBytes>{ { 0, 100 } }));
	CHECK(m.hands_off(0) && !m.hands_off(1) && m.shape.stages[0].shard_bytes == 105500000);
	CHECK(near(m.stretch_ns(0, 1) * 4, 110e6) && near(m.stretch_ns(1, 1) * 2, 85e6) && near(m.stretch_ns(0, 3) * 4, 126e6));
}

TEST(a_profile_of_other_stages_is_refused)
{
	SimulateOptions o;
	o.G = 3;
	o.P = 2;
	o.config.model.stage_ms = { 260, 250, 270 };
	CHECK(build(o, 1)->env.model.stretch_ns(1, 1) < build(o, 1)->env.model.stretch_ns(2, 1));
	o.G = 2;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
}
