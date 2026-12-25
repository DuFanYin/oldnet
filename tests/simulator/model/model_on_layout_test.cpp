// Tests of the model on a layout (simulator/model/model_on_layout.h): a KV cache's bytes by its stage, as the profile has
// them, and a profile of other stages refused.
#include <memory>
#include <stdexcept>

#include "simulator/run/build.h"
#include "tests/check.h"

using namespace protocol;
using namespace simulator;

// a KV cache's bytes by its shard's stage, as the profile gives them (here three stages' of the target layout, whose files
// of 128 positions are of these sizes); a profile of other stages than the layout's is refused
TEST(checkpoint_bytes_by_stage)
{
	SimulateOptions o;
	o.G = 3;
	o.P = 2;
	o.config.model.checkpoint_bytes = { 569376, 137248, 274464 };
	o.config.model.checkpoint_position_bytes = { 4, 1348, 4 };
	const auto sim = build(o, 1);
	const SimulationEnvironment &w = sim->env;
	CHECK(w.model.kv_cache_bytes(0, 128) == 569888 && w.model.kv_cache_bytes(1, 128) == 309792 && w.model.kv_cache_bytes(2, 128) == 274976);
	CHECK(w.model.kv_cache_most(128) == 569888 && w.model.kv_cache_most(2048) == 137248 + 1348 * 2048);
	o.G = 2;
	CHECK_THROWS(build(o, 1), std::invalid_argument);
}
