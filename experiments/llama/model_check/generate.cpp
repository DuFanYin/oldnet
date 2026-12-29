#include "experiments/llama/model_check/generate.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <format>
#include <memory>
#include <mutex>
#include <print>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "experiments/llama/model_check/local_nodes.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "model/kv_cache.h"
#include "model/run/runner.h"
#include "protocol/base/request_steps.h"

using namespace model;
using namespace protocol;

namespace experiments {

namespace {

// A node's Runner is held by one request's step at a time: a step lets it go while it waits for the others' partial
// sums at an all-reduce, as a node's compute side does.
struct Yield final : Communicator {
	LocalCommunicator ex;
	std::atomic<uint64_t> &taken;
	std::unique_lock<std::mutex> *held = nullptr;
	Yield(LocalAllreduce &allreduce, int rank, std::atomic<uint64_t> &t)
		: ex(allreduce, rank, nullptr, nullptr),
		  taken(t)
	{
	}
	bool exchange_sum(uint32_t number, std::vector<float> &v, size_t own) override
	{
		held->unlock();
		const bool on = ex.exchange_sum(number, v, own);
		held->lock();
		taken++;
		return on;
	}
	void give_stage_output(const std::vector<float> &h) override { ex.give_stage_output(h); }
	void give_handoff(std::vector<float> &&p) override { ex.give_handoff(std::move(p)); }
	bool wait_for_handoff(std::vector<float> &v) override { return ex.wait_for_handoff(v); }
};

// With --yield, a step lets its node's Runner go mid-graph too, after every so many ops, and computes on a backend of
// its own.
struct Mid final : CpuTurn {
	int every;
	int64_t n = 0;  // ops
	std::unique_lock<std::mutex> *held = nullptr;
	std::atomic<uint64_t> &taken, &gave, &others;
	ggml_backend_ptr own_backend;
	Mid(int e, std::atomic<uint64_t> &t, std::atomic<uint64_t> &g, std::atomic<uint64_t> &x)
		: every(e),
		  taken(t),
		  gave(g),
		  others(x)
	{
		if (every > 0) {
			own_backend.reset(ggml_backend_cpu_init());
			ggml_backend_cpu_set_n_threads(own_backend.get(), 1);
			backend = own_backend.get();
		}
	}
	bool is_wanted() override { return ++n % every == 0; }
	void yield() override
	{
		const uint64_t t0 = taken.load();
		held->unlock();
		std::this_thread::yield();
		held->lock();
		gave++;
		if (++taken > t0 + 1)
			others++;
	}
};

}  // namespace

// With several requests they are computed at once: each node is one Runner, which one request's step at a time holds,
// so the requests' steps interleave at every all-reduce, and with o.yield mid-graph too.
bool gen_split(const CheckOptions &o)
{
	const int P = o.split, C = o.prompts.size();
	const int n_ctx = 2048;  // a node's (runtime/run_plan.h)
	LocalNodes nodes(o.model,
		{ .P = P,
			.splits = o.splits,
			.division = {},
			.threads = o.threads,
			.n_ctx = 0,
			.graph_cap = o.graph_cap_mib >= 0 ? static_cast<size_t>(o.graph_cap_mib * 1048576)
							  : default_graph_cap,
			.notes_steps = false });
	for (const auto &pr : o.prompts)
		if (common::narrow<int>(pr.size()) + o.n_gen > n_ctx)
			throw std::invalid_argument(std::format(
				"a prompt of {} tokens and {} generated exceed the context", pr.size(), o.n_gen));
	const int V = nodes.hparams().n_vocab;
	if (o.yield > 0 && nodes.threads_per_node() != 1)
		throw std::invalid_argument(std::format("--yield: a node's threads 1 (-t {} for --split {})", P, P));
	common::IndexedVector<std::mutex> cpu(P);               // a node's Runner: one step at a time
	common::IndexedVector<std::atomic<uint64_t>> taken(P);  // times a node's Runner was taken
	std::atomic<uint64_t> gave{ 0 }, others{ 0 };           // let go mid-graph; and another step had it meanwhile
	common::IndexedVector<std::vector<int32_t>> gen(C);
	std::vector<std::thread> th;
	for (int c = 0; c < C; c++)
		th.emplace_back([&, c] {
			const std::vector<int32_t> &prompt = o.prompts[c];
			LocalAllreduce allreduce(P);
			common::IndexedVector<std::unique_ptr<KvCache>> kv;
			common::IndexedVector<std::unique_ptr<Yield>> ex;
			common::IndexedVector<std::unique_ptr<Mid>> mid;
			for (int k = 0; k < P; k++) {
				{
					std::lock_guard<std::mutex> g(cpu[k]);
					kv.push_back(std::make_unique<KvCache>());
					kv[k]->init(nodes.node(0, k).model, nodes.node(0, k).cpu->backend, n_ctx);
				}
				ex.push_back(std::make_unique<Yield>(allreduce, k, taken[k]));
				mid.push_back(std::make_unique<Mid>(o.yield, taken[k], gave, others));
			}
			std::vector<float> logits(static_cast<size_t>(V));
			auto step = [&](const int32_t *tokens, int T, bool final, bool again,
					    const int32_t *next = nullptr, int next_T = 0) {
				common::IndexedVector<StepOutput> out(P);
				std::vector<std::thread> rk;
				for (int k = 0; k < P; k++)
					rk.emplace_back([&, k] {
						StepInput in{ tokens, nullptr, T, false };
						in.skips_head = !final;
						in.next_has_same_size = again;
						in.next_tokens = next;  // the next chunk's rows read ahead
									// (StepJob::next_tokens)
						in.next_token_count = next_T;
						in.cpu_turn = o.yield > 0 ? mid[k].get() : nullptr;
						std::unique_lock<std::mutex> g(cpu[k]);
						taken[k]++;
						ex[k]->held = mid[k]->held = &g;
						nodes.node(0, k).runner->run_step(*kv[k], in, out[k], ex[k].get());
					});
				for (auto &t : rk)
					t.join();
				if (final)
					for (int k = 0; k < P; k++) {
						std::lock_guard<std::mutex> g(cpu[k]);
						nodes.compute_head_rows(0, k, out[k], logits);
					}
			};
			// the steps, and whether each is followed by one of as many tokens, as a node is told
			// (StepJob::next_has_same_size)
			const RequestSteps steps(common::narrow<int>(prompt.size()), o.chunk_len, o.n_gen);
			const int last = steps.prompt_step_count() + o.n_gen - 2;
			for (int i = 0; i < steps.prompt_step_count(); i++)
				step(prompt.data() + steps.first_position(i), steps.token_count(i),
					steps.yields_token(i),
					i < last && steps.token_count(i + 1) == steps.token_count(i),
					i + 1 < steps.prompt_step_count() ? prompt.data() + steps.first_position(i + 1)
									  : nullptr,
					i + 1 < steps.prompt_step_count() ? steps.token_count(i + 1) : 0);
			for (int g = 0; g < o.n_gen; g++) {
				const int32_t t = greedy(logits.data(), V);
				gen[c].push_back(t);
				if (g + 1 < o.n_gen)
					step(&t, 1, true, g + 2 < o.n_gen);
			}
			for (int k = 0; k < P; k++) {  // its graphs go with it
				std::lock_guard<std::mutex> g(cpu[k]);
				kv[k].reset();
				mid[k].reset();
			}
		});
	for (auto &t : th)
		t.join();
	for (int k = 0; k < P; k++) {
		const GraphStats g = nodes.node(0, k).runner->graph_stats();
		if (g.kept || g.bytes)
			throw std::logic_error(std::format(
				"node {}: {} graphs ({} bytes) kept after every state went", k, g.kept, g.bytes));
	}
	const GraphStats g0 = nodes.node(0, 0).runner->graph_stats();
	std::println("node 0's graphs: {} built, {} kept ones run again, {} evicted, at most {:.1f} MiB kept", g0.built,
		g0.again, g0.evicted, common::ratio(g0.most, 1 << 20));
	if (o.yield > 0)
		std::println(
			"the nodes let go mid-graph {} times, another request's step had the node meanwhile {} times",
			gave.load(), others.load());
	for (int c = 0; c < C; c++) {
		const std::string path = C == 1 ? o.gen : o.gen + "." + std::to_string(c);
		FILE *f = fopen(path.c_str(), "w");
		if (!f)
			throw std::system_error(errno, std::generic_category(), std::format("cannot write {}", path));
		std::print(f, "prompt");
		for (int32_t t : o.prompts[c])
			std::print(f, " {}", t);
		std::println(f, "");
		for (int32_t t : gen[c])
			std::println(f, "{}", t);
		fclose(f);
		std::println("{}: {} prompt tokens in {} steps (chunks of at most {}), {} generated", path,
			o.prompts[c].size(),
			RequestSteps(common::narrow<int>(o.prompts[c].size()), o.chunk_len, o.n_gen)
				.prompt_step_count(),
			o.chunk_len, o.n_gen);
	}
	return true;
}

}  // namespace experiments
