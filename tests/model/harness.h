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
#include "model/run/pad.h"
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

// the duo256m (device/spec.h) with its CPU emulated: 21.4 times the host's, both kinds of op
inline DeviceSpec duo()
{
	DeviceSpec d = duo256m();
	d.ops = d.sw = 21.4;
	return d;
}

// this thread retiring n instructions in user mode (and up to some thousands more)
inline void retire(uint64_t n)
{
	volatile uint64_t x = 0;
	const uint64_t end = thread_instructions() + n;
	while (thread_instructions() < end)
		for (int i = 0; i < 1000; i++)
			x = x + i;
}

// "op <kind>" and x for each of 8 tokens
inline std::string op_line(const std::string &kind, double x)
{
	std::string l = "op " + kind;
	for (int T = 1; T <= 8; T++)
		l += " " + std::to_string(x);
	return l;
}

// a made-up table of the other ops' costs, for steps of up to 8 tokens: 1 ns an instruction outside graphs (a
// million instructions: 1 ms of the host's), over instructions of an op alone, and the op lines given
inline OpCosts made_up_ops(const std::vector<std::string> &ops, uint64_t over = 0)
{
	std::vector<std::string> ls = { "ops 8 " + std::to_string(over) + " 1" };
	ls.insert(ls.end(), ops.begin(), ops.end());
	OpCosts t;
	std::string why;
	if (!t.parse(ls, why))
		throw std::runtime_error("made_up_ops: " + why);  // the test fails (tests::run)
	return t;
}
