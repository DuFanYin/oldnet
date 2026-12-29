// kv-cache-check: whether a KV cache saved by one node and loaded by another goes on bit for bit on the real model, how
// many bytes it is, and how long saving and loading take on this host.
//
//   kv-cache-check MODEL.gguf [positions]
//
// The first three stages of 20 x 16, which are of every kind (layer 1 reads the n-gram table, layer 3 is an attention
// layer), run a request with all their nodes in this process, on real all-reduces. One node of each stage logs what it
// takes and gives. Then other nodes of its shard compute by that log. Exit 1 if a node of one thread differs.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <print>
#include <string>
#include <thread>
#include <vector>

#include "common/grid.h"
#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/parse_number.h"
#include "device/clock.h"
#include "experiments/llama/model_check/local_nodes.h"
#include "experiments/stand_ins.h"
#include "model/gguf_model.h"
#include "model/hparams.h"
#include "model/shard.h"
#include "protocol/base/request_steps.h"
#include "tests/model/logged_steps.h"

using namespace model;
using namespace experiments;

namespace {

constexpr int G = 20, P = 16, stages_run = 3, logged_rank = 5;
constexpr int chunk_length = 8;

struct LoggedShard {
	ShardSpec spec;
	std::vector<LoggedStep> logs;
	std::map<size_t, std::vector<char>> saved;  // by the step it was saved after
};

int differing_checks = 0;

// Whether a difference is a failure of the check.
enum class Expected { same_bits, any };
void report(const std::string &what, const std::optional<std::string> &difference, Expected expected)
{
	differing_checks += expected == Expected::same_bits && difference;
	std::println("{}: {}", what, difference ? "DIFFERENT, " + *difference : "the same bits");
	fflush(stdout);
}

// Every node of the stages computes the request. The logged ones save their KV caches after the steps `to_save`.
void run_request(const std::string &path, const protocol::RequestSteps &steps, const std::vector<int32_t> &tokens,
	const std::vector<size_t> &to_save, common::IndexedVector<LoggedShard> &shards, int n_ctx)
{
	common::Grid<std::unique_ptr<ShardNode>> nodes(stages_run, P);
	for (int stage = 0; stage < stages_run; stage++)
		for (int rank = 0; rank < P; rank++) {
			ShardSpec spec = shards[stage].spec;
			spec.rank = rank;
			nodes[stage, rank] = std::make_unique<ShardNode>(path, spec, n_ctx);
		}
	for (LoggedShard &shard : shards)
		shard.logs.resize(common::narrow<size_t>(steps.step_count()));
	LocalAllreduce allreduce(P);
	for (size_t step = 0; step < shards[0].logs.size(); step++) {
		StageHandoff incoming;
		for (int stage = 0; stage < stages_run; stage++) {
			StageHandoff outgoing{ common::IndexedVector<std::vector<float>>(P),
				common::IndexedVector<std::vector<char>>(P) };
			std::vector<std::jthread> threads;
			for (int rank = 0; rank < P; rank++)
				threads.emplace_back([&, rank] {
					ShardNode &node = *nodes[stage, rank];
					LocalCommunicator others(
						allreduce, rank, stage > 0 ? &incoming : nullptr, &outgoing);
					std::vector<LoggedStep> now(step + 1 < shards[0].logs.size() ? 2 : 1);
					for (size_t i = 0; i < now.size(); i++) {
						const int number = common::narrow<int>(step + i);
						const auto first = tokens.begin() + steps.first_position(number);
						now[i].tokens.assign(first, first + steps.token_count(number));
					}
					if (stage > 0)
						now[0].stage_input = incoming.stage_outputs[rank];
					node.compute(now, 0, others);
					if (rank == logged_rank)
						shards[stage].logs[step] = std::move(now[0]);
				});
			threads.clear();
			incoming = std::move(outgoing);
			if (std::ranges::contains(to_save, step))
				shards[stage].saved[step] = nodes[stage, logged_rank]->kv_cache.save();
		}
	}
}

std::optional<std::string> compare_saved(const std::vector<char> &a, const std::vector<char> &b)
{
	if (a.size() != b.size())
		return std::format("{} bytes and {}", a.size(), b.size());
	const auto [at, other] = std::ranges::mismatch(a, b);
	if (at == a.end())
		return std::nullopt;
	size_t count = 0;
	for (size_t i = 0; i < a.size(); i++)
		count += a[i] != b[i];
	return std::format("KV cache from byte {} of {}, {} bytes in all", at - a.begin(), a.size(), count);
}

// What the steps after `step` give on the node, then its KV cache at the end.
void check_going_on(const std::string &what, ShardNode &node, const LoggedShard &shard, size_t step)
{
	const std::optional<std::string> given = replay(node, shard.logs, step + 1, shard.logs.size());
	report(std::format("{}, {} steps after it, values given", what, shard.logs.size() - step - 1), given,
		Expected::same_bits);
	report(what + ", KV cache at the end", compare_saved(shard.saved.rbegin()->second, node.kv_cache.save()),
		Expected::same_bits);
}

// A node that replays the whole log, on so many threads.
void check_replay(const std::string &path, const std::string &stage, const LoggedShard &shard, int n_ctx, int threads)
{
	ShardNode node(path, shard.spec, n_ctx, threads);
	const Expected expected = threads == 1 ? Expected::same_bits : Expected::any;
	size_t next = 0, steps_differing = 0;
	std::optional<std::string> first_difference;
	for (size_t i = 0; i < shard.logs.size(); i++) {
		const std::optional<std::string> difference = replay(node, shard.logs, i, i + 1);
		steps_differing += difference.has_value();
		if (!first_difference)
			first_difference = difference;
		if (const auto saved = shard.saved.find(i); saved != shard.saved.end()) {
			report(std::format("{}, replayed with {} threads, KV cache after step {}", stage, threads, i),
				compare_saved(saved->second, node.kv_cache.save()), expected);
			next = i;
		}
	}
	if (first_difference)
		*first_difference += std::format(" ({} steps of {} differ)", steps_differing, next + 1);
	report(std::format("{}, replayed with {} threads, values given", stage, threads), first_difference, expected);
}

// What the comparison says of a KV cache loaded wrongly: without one of its tensors, and with a step too many.
void check_that_faults_are_seen(const std::string &stage, ShardNode &node, const LoggedShard &shard, size_t step)
{
	auto load = [&] {
		if (!node.kv_cache.load(shard.saved.at(step)))
			throw std::runtime_error("a saved KV cache is refused");
	};
	auto go_on = [&](const std::string &fault) {
		report(std::format("{}, WRONG ON PURPOSE after step {}, {}, values given", stage, step, fault),
			replay(node, shard.logs, step + 1, shard.logs.size() - 1), Expected::any);
	};
	int number = 0;
	for (ggml_tensor *t = ggml_get_first_tensor(node.kv_cache.ctx); t;
		t = ggml_get_next_tensor(node.kv_cache.ctx, t), number++) {
		load();
		memset(t->data, 0, ggml_nbytes(t));
		go_on(std::format("tensor {} ({} {} x {} x {}) zeroed", number, ggml_type_name(t->type), t->ne[0],
			t->ne[1], t->ne[2]));
	}
	load();
	replay(node, shard.logs, step + 1, step + 2);
	go_on("a step too many");
}

void time_work(
	const std::string &what, int runs, const std::function<void()> &before, const std::function<void()> &work)
{
	std::vector<double> ms;
	for (int run = 0; run < runs; run++) {
		before();
		const uint64_t began_at = device::device_ns();
		work();
		ms.push_back(common::ns_to_ms(device::device_ns() - began_at));
	}
	std::ranges::sort(ms);
	auto at = [&](double share) { return ms[static_cast<size_t>(share * static_cast<double>(ms.size() - 1))]; };
	std::println("{}: median {:.3f} ms, 10% {:.3f}, 90% {:.3f}, least {:.3f}, most {:.3f} ({} times)", what,
		at(0.5), at(0.1), at(0.9), ms.front(), ms.back(), runs);
}

void time_saving(const std::string &stage, ShardNode &node, const std::vector<char> &full)
{
	if (!node.kv_cache.load(full))
		throw std::runtime_error("a full KV cache is refused");
	std::vector<char> saved, other(size_t{ 256 } << 20);
	auto nothing = [] {};
	auto empty_caches = [&] {  // of the host's CPU
		for (size_t i = 0; i < other.size(); i += 64)
			other[i]++;
	};
	auto save = [&] { saved = node.kv_cache.save(); };
	auto load = [&] {
		if (!node.kv_cache.load(full))
			throw std::runtime_error("a full KV cache is refused");
	};
	time_work(stage + ", save", 300, nothing, save);
	time_work(stage + ", load", 300, nothing, load);
	time_work(stage + ", save, out of the CPU's caches", 60, empty_caches, save);
	time_work(stage + ", load, out of the CPU's caches", 60, empty_caches, load);
}

bool check(const std::string &path, int positions)
{
	Hparams hparams;
	{
		GgufModel gguf;
		gguf.open(path);
		hparams.load(gguf);
	}
	Stages stages{ {}, { .ple = true } };
	for (int stage = 0; stage <= G; stage++)
		stages.first.push_back(hparams.n_layer * stage / G);
	// The prompt goes past an ubatch of 512 and ends in a chunk of 4 where there is room.
	const int prompt_length = positions > 1200 ? 604 : positions / 3;
	const protocol::RequestSteps steps(prompt_length, chunk_length, positions - prompt_length + 1);
	const size_t last = common::narrow<size_t>(steps.step_count() - 1),
		     prompt_end = common::narrow<size_t>(steps.prompt_step_count() - 1);
	const std::vector<size_t> to_save = { prompt_end / 2, prompt_end, prompt_end + (last - prompt_end) / 3,
		prompt_end + (last - prompt_end) * 3 / 4, last };
	std::println("prompt {} tokens in {} steps, {} steps, {} positions; rank {} of {}", prompt_length,
		steps.prompt_step_count(), steps.step_count(), positions, logged_rank, P);
	common::IndexedVector<LoggedShard> shards(stages_run);
	for (int stage = 0; stage < stages_run; stage++)
		shards[stage].spec = shard_spec(stages, P, stage, logged_rank, hparams.n_vocab);
	run_request(path, steps, stand_in_tokens(positions, hparams.n_vocab), to_save, shards, positions);
	for (int stage = 0; stage < stages_run; stage++) {
		const LoggedShard &shard = shards[stage];
		const std::string name = std::format("stage {}", stage);
		ShardNode first(path, shard.spec, positions);
		for (const auto &[step, saved] : shard.saved)
			std::println("{}, saved after step {}, {} positions: {} bytes", name, step,
				steps.end_position(common::narrow<int>(step)), saved.size());
		for (const auto &[step, saved] : shard.saved) {
			if (step == last)
				continue;
			const std::string after = std::format("{}, saved after step {}", name, step);
			ShardNode another(path, shard.spec, positions);  // it has computed nothing
			if (!another.kv_cache.load(saved))
				throw std::runtime_error("a saved KV cache is refused");
			check_going_on(after + ", loaded by another node", another, shard, step);
			// a node that computed to there itself: saved, cleared, loaded
			first.kv_cache.clear();
			replay(first, shard.logs, 0, step + 1);
			const std::vector<char> own = first.kv_cache.save();
			first.kv_cache.clear();
			if (!first.kv_cache.load(own))
				throw std::runtime_error("a saved KV cache is refused");
			check_going_on(after + ", loaded by the node that saved it", first, shard, step);
		}
		for (const int threads : { 1, 2, 4 })
			check_replay(path, name, shard, positions, threads);
		check_that_faults_are_seen(name, first, shard, to_save[3]);
		time_saving(name, first, shard.saved.at(last));
	}
	std::println("{}: {} checks differ", differing_checks ? "FAIL" : "PASS", differing_checks);
	return differing_checks == 0;
}

}  // namespace

int main(int argc, char **argv)
try {
	const std::optional<int> positions = argc > 2 ? common::parse_number<int>(argv[2]) : std::optional(2048);
	if (argc < 2 || argc > 3 || !positions) {
		std::println(stderr, "usage: kv-cache-check MODEL.gguf [positions]");
		return 2;
	}
	return check(argv[1], *positions) ? 0 : 1;
} catch (const std::exception &error) {
	std::println(stderr, "{}", error.what());
	return 1;
}
