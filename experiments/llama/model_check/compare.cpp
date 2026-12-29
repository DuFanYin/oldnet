#include "experiments/llama/model_check/compare.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <numeric>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/grid.h"
#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "experiments/llama/model_check/local_nodes.h"
#include "experiments/llama/model_check/reference.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/cpu_backend.h"
#include "model/run/runner.h"

using namespace model;

namespace experiments {

namespace {

// StepInput::next_has_same_size of a prompt's ubatch of T tokens that ends at `end` of n, the prompt cut into ubatches
// of ubatch: the next ubatch is of as many tokens, or a ubatch of one token is followed by a decode step
bool again_after(int n, int end, int T, bool decodes)
{
	return end < n ? std::min(ubatch, n - end) == T : T == 1 && decodes;
}

// The named intermediate tensors of a step, and of the head's rows after it, if they are wanted.
struct NotedTensors final : StepWatch {
	bool wanted = false;
	std::vector<WatchedTensor> tensors;
	bool wants_tensors() const override { return wanted; }
	void on_tensor(WatchedTensor &&tensor) override { tensors.push_back(std::move(tensor)); }
	void before_step(bool wanted_)
	{
		wanted = wanted_;
		tensors.clear();
	}
};

// llama.cpp's output of a layer, of the prompt's step.
std::vector<float> layer_output(const ReferenceStep &reference, int il)
{
	std::optional<std::vector<float>> output = reference.find(std::format("l_last-{}", il));
	if (!output)
		throw std::runtime_error(std::format("{} has no output of layer {}", reference.dir(), il));
	return std::move(*output);
}

// The experts that a node's last step chose in a layer, a row of U for each token.
const common::Grid<int32_t> &experts_of(const NodeWatch &watch, int il)
{
	for (const auto &[layer, experts] : watch.experts)
		if (layer == il)
			return experts;
	throw std::logic_error(std::format("layer {} chose no experts", il));
}

// The tokens, a row each, whose experts are not llama.cpp's (its router's top ones by probs, a column an expert): a
// near tie that the rounding of the split turned the other way.
int count_rerouted(const common::Grid<float> &probs, const common::Grid<int32_t> &experts)
{
	int rerouted = 0;
	for (int t = 0; t < experts.rows(); t++) {
		std::vector<int> idx(probs.row(t).size());
		std::iota(idx.begin(), idx.end(), 0);
		const auto top_end = idx.begin() + experts.columns();
		std::partial_sort(
			idx.begin(), top_end, idx.end(), [&](int a, int b) { return probs[t, a] > probs[t, b]; });
		std::vector<int> want_e(idx.begin(), top_end), got(experts.row(t).begin(), experts.row(t).end());
		std::sort(want_e.begin(), want_e.end());
		std::sort(got.begin(), got.end());
		rerouted += want_e != got;
	}
	return rerouted;
}

// What a node's steps took, as the mean of a step.
class MeanStepTimes {
public:
	void add(const model::StepTimes &times)
	{
		build_ms_ += common::ns_to_ms(times.build_ns);
		compute_ms_ += common::ns_to_ms(times.compute_ns);
		wait_ms_ += common::ns_to_ms(times.wait_ns);
		graph_count_ += times.graphs;
		step_count_++;
	}

	// One line, after `whose`.
	void print(const std::string &whose) const
	{
		const double n = static_cast<double>(step_count_);
		std::println(
			"{}, per step: {:.0f} graphs, build {:.2f} ms, compute {:.2f} ms, waiting for the others {:.2f} ms",
			whose, common::ratio(graph_count_, step_count_), build_ms_ / n, compute_ms_ / n, wait_ms_ / n);
	}

private:
	double build_ms_ = 0, compute_ms_ = 0, wait_ms_ = 0;
	uint64_t graph_count_ = 0, step_count_ = 0;
};

}  // namespace

bool check_ref(const CheckOptions &o)
{
	const Reference reference(o.dir);
	const std::vector<int32_t> &prompt = reference.prompt;
	const common::IndexedVector<int32_t> &gen = reference.generated;
	const int prompt_length = common::narrow<int>(prompt.size());
	Model m;
	if (!m.load(o.model, ShardSpec::whole()))
		throw std::runtime_error(std::format("{} not loaded", o.model));
	const CpuBackend cpu(o.threads);
	KvCache kv;
	kv.init(m, cpu.backend, std::max(2048, prompt_length + gen.size()));
	NotedTensors noted;
	Runner r(m, cpu.backend, { .watch = &noted });
	const int V = m.hp.n_vocab;
	std::println(
		"weights: {:.2f} GiB, {:.2f} repacked, {:.2f} private; tables {:.2f} GiB read by rows; prompt {} tokens, {} "
		"reference tokens",
		common::ratio(m.w.bytes, 1 << 30), common::ratio(m.w.repacked, 1 << 30),
		common::ratio(m.w.priv, 1 << 30), common::ratio(m.table_bytes(), 1 << 30), prompt_length, gen.size());

	double worst = 0;
	StepOutput out;
	std::vector<float> logits;
	// the prompt in ubatches of ubatch tokens, as llama.cpp; with a long prompt the reference keeps
	// no prefill tensors (dump-ref --from-step 1), only those of the decode steps
	const std::optional<ReferenceStep> step0 = reference.find_step(0);
	int last = 0;
	for (int b0 = 0; b0 < prompt_length; b0 += ubatch) {
		last = std::min(ubatch, prompt_length - b0);
		const int end = b0 + last;
		noted.before_step(step0 && end == prompt_length);
		StepInput in{ prompt.data() + b0, nullptr, last, true };
		in.next_has_same_size = again_after(prompt_length, end, last, gen.size() > 1);
		if (end < prompt_length) {  // the next ubatch's rows read ahead, as a node of stage 0 reads them
			in.next_tokens = prompt.data() + end;
			in.next_token_count = std::min(ubatch, prompt_length - end);
		}
		r.run_step(kv, in, out);
		r.compute_head(out.head_input.data(), last, logits);  // the head's rows on its input (all of them here)
	}
	if (step0) {
		std::println("prefill:");
		worst = fmax(worst, compare(*step0, noted.tensors, false));
	}
	int match = 0, first_miss = -1;
	int tok = greedy(logits.data() + int64_t{ V } * (last - 1), V);
	for (int k = 0; k < gen.size(); k++) {
		if (tok == gen[k])
			match++;
		else if (first_miss < 0)
			first_miss = k;
		if (k + 1 == gen.size())
			break;
		const std::optional<ReferenceStep> step = k + 1 <= 2 ? reference.find_step(k + 1) : std::nullopt;
		noted.before_step(step.has_value());
		int32_t t = gen[k];  // the reference token, so that the steps stay comparable
		StepInput in{ &t, nullptr, 1, false };
		in.next_has_same_size = k + 2 < gen.size();
		r.run_step(kv, in, out);
		r.compute_head(out.head_input.data(), 1, logits);
		if (step) {
			std::println("decode step {}:", k + 1);
			worst = fmax(worst, compare(*step, noted.tensors, getenv("MODEL_CHECK_VERBOSE") != nullptr));
		}
		tok = greedy(logits.data(), V);
	}
	const GraphStats gs = r.graph_stats();
	std::println("graphs: {} built, {} kept ones run again, {} evicted, at most {:.1f} MiB kept", gs.built,
		gs.again, gs.evicted, common::ratio(gs.most, 1 << 20));
	std::print("greedy tokens: {} of {} match the reference", match, gen.size());
	if (first_miss >= 0)
		std::print(", first difference at {}", first_miss);
	bool ok = worst == 0 && match == gen.size();
	std::println("\n{}", ok ? "PASS: bit for bit" : "FAIL");
	return ok;
}

bool check_layerwise(const CheckOptions &o)
{
	const Reference reference(o.dir);
	const std::vector<int32_t> &prompt = reference.prompt;
	Model m;
	if (!m.load(o.model, ShardSpec::whole()))
		throw std::runtime_error(std::format("{} not loaded", o.model));
	const CpuBackend cpu(o.threads);
	KvCache kv;
	kv.init(m, cpu.backend, m.hp.qsa_budget);
	const ReferenceStep ref(o.dir + "/step0");
	const int T = common::narrow<int>(prompt.size()), L = m.hp.n_layer;
	std::vector<float> in;
	StepOutput out;
	double worst = 0;
	int worst_l = -1;
	for (int il = 0; il < L; il++) {
		Runner r(m, cpu.backend, { .layers_alone = RunnerOptions::LayersAlone{ il, il } });  // layer il alone
		if (il > 0)
			in = layer_output(ref, il - 1);
		kv.clear();
		r.run_step(kv, { prompt.data(), il > 0 ? in.data() : nullptr, T, false }, out);
		double rel = relative_error(out.hidden_state, layer_output(ref, il));
		std::println("  layer {:2} ({}): rel {:.2e}", il, m.hp.is_recurrent(il) ? "deltanet" : "qsa", rel);
		if (rel > worst) {
			worst = rel;
			worst_l = il;
		}
	}
	if (worst == 0)
		std::println("layer by layer: every layer exact\nPASS: bit for bit");
	else
		std::println("layer by layer: worst rel {:.2e} at layer {}\nFAIL", worst, worst_l);
	return worst == 0;
}

bool check_split(const CheckOptions &o)
{
	const Reference reference(o.dir);
	const std::vector<int32_t> &prompt = reference.prompt;
	const common::IndexedVector<int32_t> &gen = reference.generated;
	const int prompt_length = common::narrow<int>(prompt.size());
	const common::IndexedVector<std::vector<std::pair<int, float>>> &top = reference.top_logits;
	const int P = o.split;
	LocalNodes nodes(o.model,
		{ .P = P,
			.splits = o.splits,
			.division = {},
			.threads = o.threads,
			.n_ctx = std::max(2048, prompt_length + gen.size()) });
	const int V = nodes.hparams().n_vocab;
	double gib = 0;
	for (int k = 0; k < P; k++)
		gib = std::max(gib, common::ratio(nodes.node(0, k).model.w.bytes, 1 << 30));
	std::println(
		"split over {} nodes, {} thread(s) each, up to {:.2f} GiB of weights per node; prompt {} tokens, {} reference "
		"tokens",
		P, nodes.threads_per_node(), gib, prompt_length, gen.size());

	common::IndexedVector<StepOutput> out;
	std::vector<float> logits;
	bool same_state = true;
	// next: the next prompt chunk's tokens, its rows read ahead as a node of stage 0 reads them
	// (StepJob::next_tokens)
	auto run = [&](const int32_t *tokens, int T, bool final, bool again, const int32_t *next = nullptr,
			   int next_T = 0) {
		StepInput in{ tokens, nullptr, T, false };
		in.skips_head = !final;
		in.next_has_same_size = again;
		in.next_tokens = next;
		in.next_token_count = next_T;
		nodes.run_step(in, out);
		same_state = nodes.outputs_agree() && same_state;
		if (final)
			logits = nodes.compute_head(out);
	};
	for (int b0 = 0; b0 < prompt_length; b0 += ubatch) {
		const int n = std::min(ubatch, prompt_length - b0), end = b0 + n;
		const bool more = end < prompt_length;
		run(prompt.data() + b0, n, !more, again_after(prompt_length, end, n, gen.size() > 1),
			more ? prompt.data() + end : nullptr, more ? std::min(ubatch, prompt_length - end) : 0);
	}

	// the prefill's last position against llama.cpp's
	if (const std::optional<ReferenceStep> step0 = reference.find_step(0))
		if (const std::optional<std::vector<float>> want = step0->find("result_output");
			want && want->size() >= logits.size()) {
			const std::vector<float> lastcol(want->end() - std::ssize(logits), want->end());
			std::println(
				"prefill, last position: logits rel error {:.2e}", relative_error(logits, lastcol));
		}
	int match = 0;
	double worst_full = 0, worst_top = 0;
	MeanStepTimes times;
	std::vector<std::pair<int, float>> misses;  // step, llama.cpp's gap between its top two
	for (int k = 0; k < gen.size(); k++) {
		const int tok = greedy(logits.data(), V);
		if (k < top.size())
			for (auto [id, lg] : top[k])  // the reference keeps 4 decimals
				worst_top = std::max(
					worst_top, static_cast<double>(fabsf(logits[static_cast<size_t>(id)] - lg)));
		if (tok == gen[k])
			match++;
		else {
			misses.push_back({ k,
				k < top.size() && top[k].size() > 1 ? top[k][0].second - top[k][1].second : INFINITY });
		}
		if (const std::optional<ReferenceStep> step = k > 0 ? reference.find_step(k) : std::nullopt)
			if (const std::optional<std::vector<float>> want = step->find("result_output");
				want && want->size() == logits.size()) {
				worst_full = std::max(worst_full, relative_error(logits, *want));
				if (getenv("MODEL_CHECK_VERBOSE"))
					std::println("decode step {}: logits rel error {:.2e}", k,
						relative_error(logits, *want));
			}
		if (k + 1 == gen.size())
			break;
		int32_t t = gen[k];  // the reference token, so that the steps stay comparable
		run(&t, 1, true, k + 2 < gen.size());
		times.add(out[0].times);
	}
	times.print("decode, node 0");
	std::println(
		"logits of decode steps 1-2: rel error {:.2e}; top 5 logits of every step: largest difference {:.4f}",
		worst_full, worst_top);
	std::println("hidden states of the {} nodes: {}", P, same_state ? "identical at every step" : "DIFFERENT");
	std::print("greedy tokens: {} of {} match the reference", match, gen.size());
	for (auto [k, gap] : misses)
		std::print("; step {} (llama.cpp's top two {:.4f} apart)", k, gap);
	// with P > 1 the sums are added in another order, whose rounding the layers amplify: the logits are only
	// reported, and what must hold is that the nodes agree (and each layer alone: check_split_layerwise)
	const bool exact = worst_full == 0 && match == gen.size();
	const bool ok = same_state && (P > 1 || exact);
	std::println("\n{}",
		!ok             ? "FAIL"
			: exact ? "PASS: bit for bit"
				: "PASS: the nodes agree (rounding apart from llama.cpp, see above)");
	return ok;
}

bool check_split_layerwise(const CheckOptions &o)
{
	const Reference reference(o.dir);
	const std::vector<int32_t> &prompt = reference.prompt;
	const int P = o.split;
	LocalNodes nodes(o.model, { .P = P, .splits = o.splits, .division = {}, .threads = o.threads });
	const ReferenceStep ref(o.dir + "/step0");
	const Hparams &hp = nodes.hparams();
	const int T = common::narrow<int>(prompt.size()), L = hp.n_layer;
	std::vector<float> in;
	common::IndexedVector<StepOutput> out;
	double worst = 0;
	std::vector<double> rel_dn, rel_qsa;
	bool all_same = true;
	for (int il = 0; il < L; il++) {
		// layer il alone, as check_layerwise: the hidden state whole in and out, as the reference has it
		nodes.narrow_to_layers(il, il);
		nodes.restart(false);
		if (il > 0)
			in = layer_output(ref, il - 1);
		nodes.run_step({ prompt.data(), il > 0 ? in.data() : nullptr, T, false }, out);
		const bool same = nodes.outputs_agree();
		const double rel = relative_error(out[0].hidden_state, layer_output(ref, il));
		int rerouted = -1;
		if (std::optional<std::vector<float>> probs = ref.find(std::format("ffn_moe_probs-{}", il));
			probs && std::ssize(*probs) == int64_t{ hp.n_expert } * T)
			rerouted = count_rerouted(common::Grid<float>(std::move(*probs), hp.n_expert),
				experts_of(nodes.node(0, 0).watch, il));
		worst = std::max(worst, rel);
		(hp.is_recurrent(il) ? rel_dn : rel_qsa).push_back(rel);
		std::println("  layer {:2} ({}): rel {:.2e}{}{}", il, hp.is_recurrent(il) ? "deltanet" : "qsa", rel,
			rerouted > 0           ? std::format(", {} token(s) routed to other experts", rerouted)
				: rerouted < 0 ? ", no reference routing"
					       : "",
			same ? "" : ", nodes DIFFER");
		all_same = all_same && same;
	}
	// Rounding may move one layer much further than the others (an input on a rounding boundary of a quantized
	// product), so the median of a kind is held to less than each layer is: a wrong share of a tensor moves every
	// layer of its kind.
	auto median = [](std::vector<double> v) {
		std::sort(v.begin(), v.end());
		return v.empty() ? 0.0 : v[v.size() / 2];
	};
	const double med_dn = median(rel_dn), med_qsa = median(rel_qsa);
	const bool ok = all_same && (P == 1 ? worst == 0 : med_dn <= 1e-6 && med_qsa <= 1e-6 && worst <= 1e-2);
	std::println(
		"split over {} nodes, layer by layer: median rel {:.2e} (deltanet), {:.2e} (qsa), worst {:.2e}\n{}", P,
		med_dn, med_qsa, worst,
		!ok              ? "FAIL"
			: P == 1 ? "PASS: bit for bit"
				 : "PASS: rounding (medians within 1e-6, every layer within 1e-2)");
	return ok;
}

}  // namespace experiments
