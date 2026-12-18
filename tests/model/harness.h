// What the model's tests (tests/model/main.cpp) share: CHECK, and the fixtures of several files' tests.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "base/clock.h"
#include "device/pad.h"
#include "ggml-cpu.h"
#include "layout/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"

using namespace base;
using namespace model;

inline int checks = 0;

#define CHECK(c)                                                                     \
	do {                                                                         \
		checks++;                                                            \
		if (!(c)) {                                                          \
			fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
			exit(1);                                                     \
		}                                                                    \
	} while (0)

// a Milk-V Duo 256M's numbers, as emulator/devices.py gives them
inline Device duo()
{
	Device d;
	d.ops = d.sw = 21.4;
	d.gbs = 0.4;
	d.cache = 512 * 1024;
	d.storage = StorageSpec{ 20, 0.5 };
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
	if (!t.parse(ls, why)) {
		fprintf(stderr, "made_up_ops: %s\n", why.c_str());
		exit(1);
	}
	return t;
}
