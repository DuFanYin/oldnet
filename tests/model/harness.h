// What the model's tests share: the fixtures of several files' tests.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "device/clock.h"
#include "ggml-cpu.h"
#include "model/costs/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"
#include "tests/check.h"

using namespace device;
using namespace model;

// two all-reduces alike: of as many bytes their own and added
inline bool alike(const AllreduceSpec &a, const AllreduceSpec &b) { return a.own == b.own && a.added == b.added; }
inline bool alike(const std::vector<AllreduceSpec> &a, const std::vector<AllreduceSpec> &b)
{
	return std::equal(a.begin(), a.end(), b.begin(), b.end(),
		[](const AllreduceSpec &x, const AllreduceSpec &y) { return alike(x, y); });
}
