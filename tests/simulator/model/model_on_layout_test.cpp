// Tests of the model on a layout (simulator/model/model_on_layout.h): a profile of other stages than the layout's refused.
#include <memory>
#include <stdexcept>

#include "simulator/run/build.h"
#include "tests/check.h"

using namespace protocol;
using namespace simulator;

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
