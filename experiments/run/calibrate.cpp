// calibrate: the tables of the host's costs a device's time is charged by (runtime/emulated/host_costs.h), the
// products' (MatmulCosts) of every shard of the plan's layout, split as its nodes split their layers (by its link,
// settings and device), then the other ops' (OpCosts), for steps of up to its chunk's tokens, measured once on the CPU
// it runs on, as the plan's lines (runtime/run_plan.h) on stdout: experiments.run's, made before a run's nodes start,
// for every node alike. Of each kind of weights the layout's shards hold (their union) only the largest matrix is read;
// the other ops are measured on the steps of a shard of each stage (op_samples). The costs are the host's ns at the
// clock its core ran at meanwhile, which only a locked core's is known beforehand; the last line on stdout says it, for
// the device's time to be reckoned at: "clock <GHz>" (no plan's line). What it measured, where (the CPU, how busy its
// core's other thread was meanwhile) and in how long go to stderr.
//
//   calibrate --plan F
#include <malloc.h>
#include <sys/resource.h>

#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <print>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "device/clock.h"
#include "model/gguf_model.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/cpu_backend.h"
#include "model/run/runner.h"
#include "runtime/emulated/measure_costs.h"
#include "runtime/node/budget.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace experiments {

namespace {

// an all-reduce: at once, and a value as if each node gave this one's partial sum (its own share standing for each
// node's, the rest for the sum)
struct Wait : Communicator {
	int P = 1;
	std::vector<float> p;
	bool sum(uint32_t, std::vector<float> &v, size_t own) override
	{
		if (own) {
			p.assign(v.begin(), v.end());
			v.resize((size_t)P * own + (p.size() - own));
			for (int r = 0; r < P; r++)
				std::copy_n(p.begin(), own, v.begin() + (long)((size_t)r * own));
			std::copy(p.begin() + (long)own, p.end(), v.begin() + (long)((size_t)P * own));
		}
		return true;
	}
	// the handoff: given and not waited for; the stage before's sum at once (its value as given: 0s)
	void hand_on(const std::vector<float> &) override {}
	void give(std::vector<float> &&) override {}
	bool handed_sum(std::vector<float> &) override { return true; }
};

// The clock of the core while this thread did the work measured: its cycles in user mode against its time there (the
// kernel's part of its time has no cycles counted: device::ThreadCounters)
struct Clock {
	uint64_t cycles = 0, ns = 0;
	void over(const std::function<void()> &work)
	{
		const uint64_t c = thread_counters().read().cycles, t = user_ns();
		work();
		cycles += thread_counters().read().cycles - c;
		ns += user_ns() - t;
	}
	double ghz() const
	{
		if (!cycles || !ns)
			throw std::runtime_error(
				"the host counts no cycles of this thread (kernel.perf_event_paranoid above 2): the clock the costs are measured at is not known");
		return (double)cycles / (double)ns;
	}
	static uint64_t user_ns()
	{
		rusage u;
		getrusage(RUSAGE_THREAD, &u);
		return (uint64_t)u.ru_utime.tv_sec * 1000000000ull + (uint64_t)u.ru_utime.tv_usec * 1000;
	}
};

constexpr int cost_runs = 3;  // the ops' costs: the least of so many runs of the same steps

// The ops' samples (OpSampler, runtime/emulated/measure_costs.h) of steps of m as a node computes
// them, each of runs one run: from position 0 steps of 1, 2, ... cols tokens in turn, until each count has been run
// and two of QSA's blocks are complete (a step that completes one pools it: ops of their own); after each step of a
// token, the shard's rows of the head on its input (a decode step's). The state cleared before each run; every run
// the same inputs (token ids, and a stand-in for a node before's hidden state), a state and a Runner of its own.
void op_samples(Model &m, ggml_backend_t be, int cols, std::vector<OpSamples> &runs)
{
	std::vector<int> Ts;
	int n = 0;
	for (int k = 0; k < cols || n < 2 * m.hp.kpool; k++) {
		Ts.push_back(k % cols + 1);
		n += Ts.back();
	}
	std::vector<int32_t> tokens(n);
	for (size_t i = 0; i < tokens.size(); i++)
		tokens[i] = (int32_t)((i * 7919 + 13) % (uint64_t)m.hp.n_vocab);
	std::vector<float> hidden((size_t)handed_floats(m.shard.shard_hparams, m.shard.P) * cols);
	uint32_t x = 12345;
	for (float &v : hidden) {
		x = x * 1664525u + 1013904223u;
		v = ((x >> 8) / 16777216.0f - 0.5f) * 0.2f;
	}
	KvCache kv;
	kv.init(m, be, n);
	OpSampler sampler(m.w);
	Runner r(m, be, &sampler);
	Wait ex;
	ex.P = m.shard.P;
	StepOutput out;
	std::vector<float> logits;
	for (OpSamples &run : runs) {
		kv.clear();
		sampler.sample_into(run);
		int done = 0;
		for (int T : Ts) {
			StepInput in;
			in.tokens = tokens.data() + done;
			in.hidden = m.shard.has_embd ? nullptr : hidden.data();
			in.T = T;
			in.again = true;  // run again in the next run
			r.step(kv, in, out, m.shard.P > 1 ? &ex : nullptr);
			if (T == 1)
				r.head(out.head_input.empty() ? hidden.data() : out.head_input.data(), 1, logits);
			done += T;
		}
	}
}

// After the products: the other ops' costs (OpCosts) for steps of up to cols tokens, on a shard of each
// stage (its first: every rank's ops are of the same kinds), loaded as its node loads it (op_samples, cost_runs runs;
// over_cpu the products', MatmulCosts::over); the plan's lines out
void ops(const std::string &path, const Hparams &hp, const Stages &st, int P, int cols, uint64_t over_cpu, Clock &clock)
{
	const uint64_t t0 = device_ns();
	CpuBackend cpu(1);
	SiblingLoad sib;
	sib.start();
	std::vector<OpSamples> runs(cost_runs);
	for (int g = 0; g < st.G(); g++) {
		Model m;
		if (!m.load(path, shard_spec(st, P, g, 0, hp.n_vocab), true))
			throw std::runtime_error(std::format("stage {}'s first shard not loaded", g));
		clock.over([&] { op_samples(m, cpu.be, cols, runs); });
	}
	const std::string where = sib.line();
	const OpCosts t = OpSamples::least(runs, cols, over_cpu);
	for (const std::string &l : t.lines())
		std::println("{}", l);
	std::println(stderr, "ops of a shard of each of the {} stages: {} kinds, measured in {:.2f} s on {}: {}",
		st.G(), t.kinds.size(), (device_ns() - t0) / 1e9, where, t.str());
}

// Every shard's kinds of weights, as their nodes would load them (Weights::placed), the largest
// matrix of each kind read (into its node's buffer type), the kinds measured; the plan's lines out
MatmulCosts products(GgufModel &g, const Hparams &hp, const Stages &st, int P, int cols, Clock &clock)
{
	const int G = st.G();
	const uint64_t t0 = device_ns();
	struct Rep {
		int shard = -1;
		std::string name;
		size_t bytes = 0;  // a matrix's
	};
	std::map<std::tuple<int, std::string, int64_t, bool>, Rep> kinds;
	auto spec_of = [&](int s) { return shard_spec(st, P, s / P, s % P, hp.n_vocab); };
	for (int s = 0; s < G * P; s++)
		for (const PlacedTensor &w :
			Weights::placed(g, shard_weight_spec(hp, model_shard(hp, spec_of(s)), true))) {
			Rep &r = kinds[{ (int)w.type, w.buft, w.ne[0], w.ne[2] > 1 }];
			const size_t bytes = ggml_row_size(w.type, w.ne[0]) * w.ne[1];
			if (r.shard < 0 || bytes > r.bytes || (bytes == r.bytes && w.name < r.name))
				r = { s, w.name, bytes };
		}
	std::map<int, std::set<std::string>> by_shard;
	for (const auto &[k, r] : kinds)
		by_shard[r.shard].insert(r.name);
	g.drop_metadata();
	std::vector<std::unique_ptr<Weights>> held;
	std::vector<const ggml_tensor *> reps;
	size_t read = 0;
	for (const auto &[s, names] : by_shard) {
		WeightSpec spec = shard_weight_spec(hp, model_shard(hp, spec_of(s)), true);
		spec.want = [&names](const std::string &n) { return names.count(n) > 0; };
		held.push_back(std::make_unique<Weights>());
		held.back()->load(g, spec);
		for (const auto &[n, t] : held.back()->index)
			reps.push_back(t);
		read += held.back()->bytes;
	}
	const uint64_t t1 = device_ns();
	CpuBackend cpu(1);
	ggml_backend_t be = cpu.be;
	SiblingLoad sib;
	sib.start();
	MatmulCosts costs;
	clock.over([&] { costs = measure_matmul_costs(be, reps, cols, hp.n_used); });
	const std::string where = sib.line();
	if (costs.kinds.size() != kinds.size())
		throw std::runtime_error(std::format(
			"{} kinds of weights in the layout's shards, {} measured", kinds.size(), costs.kinds.size()));
	for (const std::string &l : costs.lines())
		std::println("{}", l);
	std::println(stderr,
		"products of the {} shards of {} x {}: {} kinds, {:.1f} MiB of weights read in {:.2f} s, measured in "
		"{:.2f} s on {}: {}",
		G * P, G, P, costs.kinds.size(), read / 1048576.0, (t1 - t0) / 1e9, (device_ns() - t1) / 1e9, where,
		costs.str());
	return costs;
}

}  // namespace

}  // namespace experiments

using namespace experiments;

int main(int argc, char **argv)
try {
	if (argc != 3 || std::string(argv[1]) != "--plan")
		throw std::invalid_argument("usage: calibrate --plan F");
	const runtime::RunPlan plan = runtime::read_plan(argv[2]);
	const std::string &model = plan.model;
	const int P = plan.layout.P, cols = plan.set.chunk_len;
	Hparams hp;
	Stages stages;
	MatmulCosts made;
	Clock clock;
	{  // the model's metadata, gone before the shards load
		GgufModel g;
		g.open(model);
		hp.load(g);
		// the layers split as the plan's nodes split them; a short context and no memory said: the division
		// only says which shard of a stage is measured, and longer contexts take long to size
		Settings set = plan.set;
		set.n_ctx = 49;
		device::DeviceSpec dev = plan.devices.kinds[0].spec;
		dev.memory = 0;
		stages = layout_budget(g, plan.layout, plan.net, set, -1, device::Devices(dev)).stages();
		made = products(g, hp, stages, P, cols, clock);
	}
	malloc_trim(0);
	ops(model, hp, stages, P, cols, made.over, clock);
	std::println("clock {:.4f}", clock.ghz());
	return 0;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
