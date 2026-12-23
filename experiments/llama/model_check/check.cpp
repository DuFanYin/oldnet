#include "experiments/llama/model_check/check.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <mutex>
#include <print>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#include "protocol/base/reduce.h"
#include "ggml-cpu.h"
#include "model/run/runner.h"
#include "protocol/base/request_steps.h"

using namespace model;
using namespace protocol;

namespace experiments {

namespace {

bool exists(const std::string &path)
{
	return access(path.c_str(), F_OK) == 0;
}

// StepInput::again of a prompt's ubatch of T tokens that ends at `end` of n, the prompt cut into ubatches of
// ubatch: the next ubatch is of as many tokens, or a ubatch of one token is followed by a decode step
bool again_after(size_t n, size_t end, int T, bool decodes)
{
	return end < n ? std::min<size_t>(ubatch, n - end) == (size_t)T : T == 1 && decodes;
}

struct ReferenceStep {
	std::string dir;
	std::map<std::string, int64_t> numel;

	void open(const std::string &d)
	{
		dir = d;
		FILE *f = fopen((d + "/index.txt").c_str(), "r");
		if (!f)
			throw std::system_error(errno, std::generic_category(), std::format("no {}/index.txt", d));
		char line[512];
		while (fgets(line, sizeof(line), f)) {		// "<name, may contain spaces> ne0 ne1 ne2 ne3"
			std::string l(line);
			while (!l.empty() && (l.back() == '\n' || l.back() == ' '))
				l.pop_back();
			int64_t ne = 1;
			for (int i = 0; i < 4; i++) {
				size_t sp = l.rfind(' ');
				if (sp == std::string::npos)
					throw std::runtime_error(std::format("bad line in {}/index.txt: {}", d, line));
				ne *= atoll(l.c_str() + sp + 1);
				l.resize(sp);
			}
			numel[l] = ne;
		}
		fclose(f);
	}

	bool load(const std::string &name, std::vector<float> &v) const
	{
		auto it = numel.find(name);
		if (it == numel.end())
			return false;
		v.resize(it->second);
		FILE *f = fopen((dir + "/" + name + ".f32").c_str(), "rb");
		if (!f)
			throw std::system_error(errno, std::generic_category(), std::format("cannot read {}/{}.f32",
			                                                                    dir, name));
		if (fread(v.data(), sizeof(float), v.size(), f) != v.size())
			throw std::runtime_error(std::format("cannot read {}/{}.f32", dir, name));
		fclose(f);
		return true;
	}
};

// <dir>/tokens.txt: "prompt id id ...", then one line per generated token starting with its id
void read_tokens(const std::string &dir, std::vector<int32_t> &prompt, std::vector<int32_t> &gen)
{
	FILE *f = fopen((dir + "/tokens.txt").c_str(), "r");
	if (!f)
		throw std::system_error(errno, std::generic_category(), std::format("no {}/tokens.txt", dir));
	char *line = nullptr;		// a long prompt's line is long: getline grows the buffer
	size_t cap = 0;
	while (getline(&line, &cap, f) > 0) {
		if (!strncmp(line, "prompt", 6)) {
			for (char *p = strtok(line + 6, " \n"); p; p = strtok(nullptr, " \n"))
				prompt.push_back(atoi(p));
		} else
			gen.push_back(atoi(line));
	}
	free(line);
	fclose(f);
	if (prompt.empty())
		throw std::runtime_error(std::format("{}/tokens.txt has no prompt", dir));
}

double rel_error(const std::vector<float> &a, const std::vector<float> &b)
{
	double d2 = 0, r2 = 0;
	for (size_t i = 0; i < b.size(); i++) {
		double d = (double)a[i] - b[i];
		d2 += d * d;
		r2 += (double)b[i] * b[i];
	}
	return sqrt(d2 / fmax(r2, 1e-30));
}

// relative error of every probe with a reference; returns the worst
double compare(const ReferenceStep &ref, const std::vector<Probe> &probes, bool verbose)
{
	double worst = 0;
	std::string worst_name;
	int n = 0;
	std::vector<float> r;
	for (const Probe &p : probes) {
		if (!ref.load(p.name, r))
			continue;
		double rel = r.size() == p.data.size() ? rel_error(p.data, r) : INFINITY;
		if (verbose)
			std::println("  {:<24} rel {:.2e}", p.name, rel);
		if (!(rel <= worst)) {
			worst = rel;
			worst_name = p.name;
		}
		n++;
	}
	std::println("  {} tensors compared in {}, worst rel {:.2e} {}", n, ref.dir, worst, worst_name);
	return worst;
}

ggml_backend_t cpu_backend(int threads)
{
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, threads);
	return be;
}

} // namespace

bool check_ref(const CheckOptions &o)
{
	std::vector<int32_t> prompt, gen;
	read_tokens(o.dir, prompt, gen);
	Model m;
	m.load(o.model, ShardSpec{}, o.private_mem);
	ggml_backend_t be = cpu_backend(o.threads);
	KvCache kv;
	kv.init(m, be, std::max<int>(2048, prompt.size() + gen.size()));
	Runner r(m, be);
	const int V = m.hp.n_vocab;
	std::println("{} weights: {:.2f} GiB, {:.2f} repacked, {:.2f} mapped, {:.2f} private; tables {:.2f} GiB read by rows; prompt {} "
	             "tokens, {} reference tokens",
	             o.private_mem ? "node-mode" : "mmap-mode", m.w.bytes / 1073741824.0, m.w.repacked / 1073741824.0,
	             m.w.mapped / 1073741824.0, m.w.priv / 1073741824.0, m.table_bytes() / 1073741824.0, prompt.size(),
	             gen.size());

	double worst = 0;
	StepOutput out;
	std::vector<float> logits;
	// the prompt in ubatches of ubatch tokens, as llama.cpp; with a long prompt the reference keeps
	// no prefill tensors (dump-ref --from-step 1), only those of the decode steps
	const bool has_step0 = exists(o.dir + "/step0/index.txt");
	int last = 0;
	for (size_t b0 = 0; b0 < prompt.size(); b0 += ubatch) {
		last = (int)std::min<size_t>(ubatch, prompt.size() - b0);
		r.probes = has_step0 && b0 + last == prompt.size();
		StepInput in{ prompt.data() + b0, nullptr, last, true };
		in.again = again_after(prompt.size(), b0 + last, last, gen.size() > 1);
		if (b0 + last < prompt.size()) {	// the next ubatch's rows read ahead, as a node of stage 0 reads them
			in.next = prompt.data() + b0 + last;
			in.next_T = (int)std::min<size_t>(ubatch, prompt.size() - b0 - last);
		}
		r.step(kv, in, out);
		r.head(out.head_input.data(), last, logits);	// the head's rows on its input (all of them here)
	}
	if (has_step0) {
		ReferenceStep s0;
		s0.open(o.dir + "/step0");
		std::println("prefill:");
		worst = fmax(worst, compare(s0, r.out_probes, false));
	}
	int match = 0, first_miss = -1;
	int tok = greedy(logits.data() + (size_t)V * (last - 1), V);
	for (size_t k = 0; k < gen.size(); k++) {
		if (tok == gen[k])
			match++;
		else if (first_miss < 0)
			first_miss = k;
		if (k + 1 == gen.size())
			break;
		const std::string sdir = o.dir + "/step" + std::to_string(k + 1);
		r.probes = k + 1 <= 2 && exists(sdir + "/index.txt");
		int32_t t = gen[k];		// the reference token, so that the steps stay comparable
		StepInput in{ &t, nullptr, 1, false };
		in.again = k + 2 < gen.size();
		r.step(kv, in, out);
		r.head(out.head_input.data(), 1, logits);
		if (r.probes) {
			ReferenceStep sk;
			sk.open(sdir);
			std::println("decode step {}:", k + 1);
			worst = fmax(worst, compare(sk, r.out_probes, getenv("MODEL_CHECK_VERBOSE") != nullptr));
		}
		tok = greedy(logits.data(), V);
	}
	const GraphStats gs = r.graph_stats();
	std::println("graphs: {} built, {} kept ones run again, {} evicted, at most {:.1f} MiB kept",
	             gs.built, gs.again, gs.evicted, gs.most / 1048576.0);
	std::print("greedy tokens: {} of {} match the reference", match, gen.size());
	if (first_miss >= 0)
		std::print(", first difference at {}", first_miss);
	bool ok = worst == 0 && match == (int)gen.size();
	std::println("\n{}", ok ? "PASS: bit for bit" : "FAIL");
	return ok;
}

bool check_layerwise(const CheckOptions &o)
{
	std::vector<int32_t> prompt, gen;
	read_tokens(o.dir, prompt, gen);
	Model m;
	m.load(o.model, ShardSpec{}, o.private_mem);
	ggml_backend_t be = cpu_backend(o.threads);
	KvCache kv;
	kv.init(m, be, m.hp.qsa_budget);
	Runner r(m, be);
	ReferenceStep ref;
	ref.open(o.dir + "/step0");
	const int T = prompt.size(), L = m.hp.n_layer, last = m.shard.last;
	std::vector<float> in, want;
	StepOutput out;
	double worst = 0;
	int worst_l = -1;
	for (int il = 0; il < L; il++) {
		// run layer il alone: the layer range of the loaded model, narrowed
		m.shard.first = m.shard.last = il;
		m.shard.has_embd = il == 0;
		m.shard.has_head_mix = false;
		if (il > 0 && !ref.load(std::format("l_last-{}", il - 1), in))
			throw std::runtime_error(std::format("no reference input for layer {}", il));
		kv.clear();
		r.step(kv, { prompt.data(), il > 0 ? in.data() : nullptr, T, false }, out);
		ref.load(std::format("l_last-{}", il), want);
		double rel = rel_error(out.hidden, want);
		std::println("  layer {:2} ({}): rel {:.2e}", il, m.hp.is_recurrent(il) ? "deltanet" : "qsa", rel);
		if (rel > worst) {
			worst = rel;
			worst_l = il;
		}
	}
	m.shard.first = 0;
	m.shard.last = last;
	if (worst == 0)
		std::println("layer by layer: every layer exact\nPASS: bit for bit");
	else
		std::println("layer by layer: worst rel {:.2e} at layer {}\nFAIL", worst, worst_l);
	return worst == 0;
}

namespace {

// P threads of one process as the nodes of a split layer: each puts its partial sum, all wait, each makes the value
// of the partial sums as the nodes do (protocol/base/reduce.h's reduce_floats: their own in rank order, the rest added in rank order), all
// wait again (so no partial sum is overwritten while being read)
struct LocalSum {
	int P;
	std::vector<std::vector<float>> partial;
	std::mutex mu;
	std::condition_variable cv;
	int arrived = 0, phase = 0;

	explicit LocalSum(int p) : P(p), partial(p) {}

	void barrier()
	{
		std::unique_lock<std::mutex> g(mu);
		const int ph = phase;
		if (++arrived == P) {
			arrived = 0;
			phase++;
			cv.notify_all();
		} else
			cv.wait(g, [&] { return phase != ph; });
	}
};

struct LocalCommunicator : Communicator {
	LocalSum &s;
	int rank;
	LocalCommunicator(LocalSum &s_, int r) : s(s_), rank(r) {}
	bool sum(uint32_t, std::vector<float> &v, size_t own) override
	{
		s.partial[rank] = v;
		s.barrier();
		std::vector<std::vector<char>> parts;
		for (int r = 0; r < s.P; r++)
			parts.emplace_back((const char *)s.partial[r].data(), (const char *)(s.partial[r].data() + s.partial[r].size()));
		std::string why;
		const std::vector<char> b = reduce_floats(parts, (v.size() - own) * sizeof(float), why);
		if (b.empty())
			throw std::logic_error(std::format("an all-reduce: {}", why));
		v.resize(b.size() / sizeof(float));
		memcpy(v.data(), b.data(), b.size());
		s.barrier();
		return true;
	}
	// the nodes of one stage: no stage before, nor after (ModelShard::handoff)
	void hand_on(const std::vector<float> &) override { throw std::logic_error("one stage: nothing handed on"); }
	void give(std::vector<float> &&) override { throw std::logic_error("one stage: no handoff"); }
	bool handed_sum(std::vector<float> &) override { throw std::logic_error("one stage: no handoff"); }
};

// every step's top 5 from dump-ref's tokens.txt: "<id> <id>:<logit> ..." after the prompt line
std::vector<std::vector<std::pair<int, float>>> read_top5(const std::string &dir)
{
	std::vector<std::vector<std::pair<int, float>>> top;
	FILE *f = fopen((dir + "/tokens.txt").c_str(), "r");
	char *line = nullptr;
	size_t cap = 0;
	while (f && getline(&line, &cap, f) > 0) {
		if (!strncmp(line, "prompt", 6))
			continue;
		std::vector<std::pair<int, float>> t;
		char *p = strchr(line, ' ');
		int id;
		float lg;
		int n;
		while (p && sscanf(p, " %d:%f%n", &id, &lg, &n) == 2) {
			t.push_back({ id, lg });
			p += n;
		}
		top.push_back(t);
	}
	free(line);
	if (f)
		fclose(f);
	return top;
}

// What checking compares of a node's last step (StepWatch): each layer's experts of every token, and a hash of the
// hidden state it ended with (FNV-1a over its words: equal on the nodes of a split layer)
struct Watched final : StepWatch {
	std::vector<std::vector<int32_t>> routes;
	uint64_t state_hash = 0;
	explicit Watched(int n_layer) : routes(n_layer) {}
	void routed(int il, const std::vector<int32_t> &experts) override { routes[il] = experts; }
	void ended(const std::vector<float> &hidden) override
	{
		state_hash = 1469598103934665603ull;
		for (float x : hidden) {
			uint32_t w;
			memcpy(&w, &x, sizeof(w));
			state_hash = (state_hash ^ w) * 1099511628211ull;
		}
	}
};

// P nodes of one stage holding all layers, the head's rows in rank order, in this process
struct SplitStage {
	int P, threads;
	std::vector<std::unique_ptr<Model>> m;
	std::vector<ggml_backend_t> be;
	std::vector<std::unique_ptr<KvCache>> kv;
	std::vector<std::unique_ptr<Runner>> r;
	std::vector<std::unique_ptr<LocalCommunicator>> ex;
	std::vector<std::unique_ptr<Watched>> watched;	// with watch, each node's
	LocalSum sum;

	// n_ctx 0: no states (the caller keeps its own); watch: the runners tell what checking compares
	SplitStage(const CheckOptions &o, int n_ctx, bool watch = true)
		: P(o.split), threads(std::max(1, o.threads / o.split)), sum(o.split)
	{
		GgufModel g;
		g.open(o.model);
		const int64_t V = g.get("output.weight").meta->ne[1];
		Hparams hp;
		hp.load(g);
		for (int k = 0; k < P; k++) {
			Stages st = Stages::whole(hp.n_layer);
			st.splits = o.splits;
			const ShardSpec spec = shard_spec(st, P, 0, k, V);	// as a node of one stage holds it
			m.push_back(std::make_unique<Model>());
			m[k]->load(o.model, spec, o.private_mem);
			be.push_back(cpu_backend(threads));
			if (n_ctx) {
				kv.push_back(std::make_unique<KvCache>());
				kv[k]->init(*m[k], be[k], n_ctx);
			}
			r.push_back(std::make_unique<Runner>(*m[k], be[k]));
			if (watch) {
				watched.push_back(std::make_unique<Watched>(hp.n_layer));
				r[k]->watch = watched[k].get();
			}
			ex.push_back(std::make_unique<LocalCommunicator>(sum, k));
		}
	}

	~SplitStage()
	{
		r.clear();
		kv.clear();
		for (ggml_backend_t b : be)
			ggml_backend_free(b);
	}

	// node k's rows of the head on the head's input its step gave, into their place among all of the logits [V]
	void head(int k, const StepOutput &out, std::vector<float> &logits)
	{
		std::vector<float> rows;
		r[k]->head(out.head_input.data(), 1, rows);
		std::copy(rows.begin(), rows.end(), logits.begin() + m[k]->shard.head_lo);
	}

	// one step on every node at once; true if their hidden states are identical
	bool step(const StepInput &in, std::vector<StepOutput> &out)
	{
		out.resize(P);
		std::vector<std::thread> th;
		for (int k = 0; k < P; k++)
			th.emplace_back([&, k] { r[k]->step(*kv[k], in, out[k], ex[k].get()); });
		for (auto &t : th)
			t.join();
		for (int k = 1; k < (int)watched.size(); k++)
			if (watched[k]->state_hash != watched[0]->state_hash)
				return false;
		return true;
	}
};

} // namespace

bool check_split(const CheckOptions &o)
{
	std::vector<int32_t> prompt, gen;
	read_tokens(o.dir, prompt, gen);
	const auto top = read_top5(o.dir);
	const int P = o.split;
	SplitStage sg(o, std::max<int>(2048, prompt.size() + gen.size()));
	auto &m = sg.m;
	const int threads = sg.threads;
	const int V = m[0]->hp.n_vocab;
	double gib = 0;
	for (auto &mk : m)
		gib = std::max(gib, mk->w.bytes / 1073741824.0);
	std::println("split over {} nodes, {} thread(s) each, up to {:.2f} GiB of weights per node; prompt {} tokens, {} reference "
	             "tokens", P, threads, gib, prompt.size(), gen.size());

	std::vector<StepOutput> out(P);
	std::vector<float> logits(V);
	bool same_state = true;
	// next: the next prompt chunk's tokens, its rows read ahead as a node of stage 0 reads them (StepJob::next)
	auto run = [&](const int32_t *tokens, int T, bool final, bool again, const int32_t *next = nullptr, int next_T = 0) {
		StepInput in{ tokens, nullptr, T, false };
		in.skip_head = !final;
		in.again = again;
		in.next = next;
		in.next_T = next_T;
		same_state = sg.step(in, out) && same_state;
		if (final)
			for (int k = 0; k < P; k++)
				sg.head(k, out[k], logits);
	};
	for (size_t b0 = 0; b0 < prompt.size(); b0 += ubatch) {
		const int n = (int)std::min<size_t>(ubatch, prompt.size() - b0);
		const bool more = b0 + n < prompt.size();
		run(prompt.data() + b0, n, !more, again_after(prompt.size(), b0 + n, n, gen.size() > 1),
		    more ? prompt.data() + b0 + n : nullptr, more ? (int)std::min<size_t>(ubatch, prompt.size() - b0 - n) : 0);
	}

	{	// the prefill's last position against llama.cpp's
		ReferenceStep s0;
		std::vector<float> want;
		if (exists(o.dir + "/step0/index.txt")) {
			s0.open(o.dir + "/step0");
			if (s0.load("result_output", want) && want.size() >= logits.size()) {
				std::vector<float> lastcol(want.end() - logits.size(), want.end());
				std::println("prefill, last position: logits rel error {:.2e}", rel_error(logits, lastcol));
			}
		}
	}
	int match = 0;
	double worst_full = 0, worst_top = 0, build = 0, compute = 0, wait = 0, graphs = 0;
	std::vector<std::pair<size_t, float>> misses;	// step, llama.cpp's gap between its top two
	for (size_t k = 0; k < gen.size(); k++) {
		const int tok = greedy(logits.data(), V);
		if (k < top.size())
			for (auto [id, lg] : top[k])	// the reference keeps 4 decimals
				worst_top = std::max(worst_top, (double)fabsf(logits[id] - lg));
		if (tok == gen[k])
			match++;
		else {
			misses.push_back({ k, k < top.size() && top[k].size() > 1 ? top[k][0].second - top[k][1].second : INFINITY });
		}
		ReferenceStep sk;
		std::vector<float> want;
		if (exists(o.dir + "/step" + std::to_string(k) + "/index.txt") && k > 0) {
			sk.open(o.dir + "/step" + std::to_string(k));
			if (sk.load("result_output", want) && want.size() == logits.size()) {
				worst_full = std::max(worst_full, rel_error(logits, want));
				if (getenv("MODEL_CHECK_VERBOSE"))
					std::println("decode step {}: logits rel error {:.2e}", k, rel_error(logits, want));
			}
		}
		if (k + 1 == gen.size())
			break;
		int32_t t = gen[k];		// the reference token, so that the steps stay comparable
		run(&t, 1, true, k + 2 < gen.size());
		build += out[0].times.build / 1e6;
		compute += out[0].times.compute / 1e6;
		wait += out[0].times.wait / 1e6;
		graphs += out[0].times.graphs;
	}
	const double n = gen.size() - 1;
	std::println("decode, node 0, per step: {:.0f} graphs, build {:.2f} ms, compute {:.2f} ms, waiting for the others {:.2f} ms",
	             graphs / n, build / n, compute / n, wait / n);
	std::println("logits of decode steps 1-2: rel error {:.2e}; top 5 logits of every step: largest difference {:.4f}",
	             worst_full, worst_top);
	std::println("hidden states of the {} nodes: {}", P, same_state ? "identical at every step" : "DIFFERENT");
	std::print("greedy tokens: {} of {} match the reference", match, gen.size());
	for (auto [k, gap] : misses)
		std::print("; step {} (llama.cpp's top two {:.4f} apart)", k, gap);
	// above P = 1 the sums are added in another order; the model turns such rounding into logits
	// some 10% apart (a 1e-5 change of layer 1's input does the same unsplit), so the logits are
	// reported, and correctness is --layerwise --split's and the nodes' agreement
	const bool exact = worst_full == 0 && match == (int)gen.size();
	const bool ok = same_state && (P > 1 || exact);
	std::println("\n{}", !ok ? "FAIL" : exact ? "PASS: bit for bit" : "PASS: the nodes agree (rounding apart from llama.cpp, see above)");
	return ok;
}

bool check_split_layerwise(const CheckOptions &o)
{
	std::vector<int32_t> prompt, gen;
	read_tokens(o.dir, prompt, gen);
	SplitStage sg(o, 2048);
	ReferenceStep ref;
	ref.open(o.dir + "/step0");
	const int T = prompt.size(), L = sg.m[0]->hp.n_layer;
	std::vector<float> in, want;
	std::vector<StepOutput> out;
	double worst = 0;
	std::vector<double> rel_dn, rel_qsa;
	bool all_same = true;
	for (int il = 0; il < L; il++) {
		for (int k = 0; k < sg.P; k++) {	// layer il alone, as check_layerwise
			Model &mk = *sg.m[k];
			mk.shard.first = mk.shard.last = il;
			mk.shard.has_embd = il == 0;
			mk.shard.has_head_mix = false;
			mk.shard.handoff = false;	// the hidden state whole in and out, as the reference has it
			sg.kv[k]->clear();
		}
		if (il > 0 && !ref.load(std::format("l_last-{}", il - 1), in))
			throw std::runtime_error(std::format("no reference input for layer {}", il));
		const bool same = sg.step({ prompt.data(), il > 0 ? in.data() : nullptr, T, false }, out);
		ref.load(std::format("l_last-{}", il), want);
		const double rel = rel_error(out[0].hidden, want);
		// tokens whose experts differ from llama.cpp's (its router's top n_used): a near tie that
		// the rounding of the split turned the other way
		int rerouted = -1;
		std::vector<float> probs;
		const int U = sg.m[0]->hp.n_used, n_expert = sg.m[0]->hp.n_expert;
		if (ref.load(std::format("ffn_moe_probs-{}", il), probs) && (int)probs.size() == n_expert * T) {
			rerouted = 0;
			for (int t = 0; t < T; t++) {
				std::vector<int> idx(n_expert);
				for (int e = 0; e < n_expert; e++)
					idx[e] = e;
				std::partial_sort(idx.begin(), idx.begin() + U, idx.end(),
						  [&](int a, int b) { return probs[(size_t)t * n_expert + a] > probs[(size_t)t * n_expert + b]; });
				std::vector<int> want_e(idx.begin(), idx.begin() + U), got(sg.watched[0]->routes[il].begin() + t * U,
										 sg.watched[0]->routes[il].begin() + (t + 1) * U);
				std::sort(want_e.begin(), want_e.end());
				std::sort(got.begin(), got.end());
				rerouted += want_e != got;
			}
		}
		worst = std::max(worst, rel);
		(sg.m[0]->hp.is_recurrent(il) ? rel_dn : rel_qsa).push_back(rel);
		std::println("  layer {:2} ({}): rel {:.2e}{}{}", il, sg.m[0]->hp.is_recurrent(il) ? "deltanet" : "qsa", rel,
		             rerouted > 0 ? std::format(", {} token(s) routed to other experts", rerouted)
		             : rerouted < 0 ? ", no reference routing" : "",
		             same ? "" : ", nodes DIFFER");
		all_same = all_same && same;
	}
	// Rounding: a typical layer stays near 1e-7. A token whose input to a quantized product sits on a
	// rounding boundary of its 8-bit blocks moves a step and its layer up to about 1e-3 (the unsplit
	// engine does the same on a 1e-5 change of its input). A wrong share of a tensor moves every
	// layer of its kind by 1e-2 and more.
	auto median = [](std::vector<double> v) {
		std::sort(v.begin(), v.end());
		return v.empty() ? 0.0 : v[v.size() / 2];
	};
	const double med_dn = median(rel_dn), med_qsa = median(rel_qsa);
	const bool ok = all_same && (sg.P == 1 ? worst == 0 : med_dn <= 1e-6 && med_qsa <= 1e-6 && worst <= 1e-2);
	std::println("split over {} nodes, layer by layer: median rel {:.2e} (deltanet), {:.2e} (qsa), worst {:.2e}\n{}", sg.P, med_dn,
	             med_qsa, worst,
	             !ok ? "FAIL" : sg.P == 1 ? "PASS: bit for bit" : "PASS: rounding (medians within 1e-6, every layer within 1e-2)");
	return ok;
}

// Every byte of a state's tensors, the cells it has not used too
static std::vector<char> all_bytes(const KvCache &s)
{
	std::vector<char> out;
	auto add = [&](const ggml_tensor *t) {
		if (!t)
			return;
		const size_t at = out.size();
		out.resize(at + ggml_nbytes(t));
		ggml_backend_tensor_get(t, out.data() + at, 0, ggml_nbytes(t));
	};
	for (const auto *vec : { &s.conv, &s.ssm, &s.k, &s.v, &s.idx_raw, &s.idx_pool })
		for (const ggml_tensor *t : *vec)
			add(t);
	add(s.ple_hist);
	return out;
}

// A state saved and taken on by a new one, as a node does with a save or a snapshot: the new one must
// be the old one byte for byte, and save the same bytes again. The old one goes, and the graphs its
// Runner kept of it with it.
static void reload(std::unique_ptr<KvCache> &kv, const Model &m, ggml_backend_t be, int n_ctx)
{
	std::vector<char> blob, again;
	kv->save(blob);
	if (KvCache::n_past_of(blob.data(), blob.size()) != kv->n_past)
		throw std::logic_error(std::format("reload: a save says it is at {}, the state is at {}",
		                                   KvCache::n_past_of(blob.data(), blob.size()), kv->n_past));
	auto fresh = std::make_unique<KvCache>();
	fresh->init(m, be, n_ctx);
	if (!fresh->fits(blob.data(), blob.size()) || fresh->fits(blob.data(), blob.size() - 1))
		throw std::logic_error(std::format("reload: a save of {} bytes at {} does not fit as it should",
		                                   blob.size(), kv->n_past));
	fresh->load(blob.data(), blob.size());
	fresh->save(again);
	if (again != blob || fresh->n_past != kv->n_past || fresh->tokens != kv->tokens ||
	    all_bytes(*fresh) != all_bytes(*kv))
		throw std::logic_error(std::format("reload: the state taken on from a save of {} bytes at {} is not the one saved",
		                                   blob.size(), kv->n_past));
	kv = std::move(fresh);
}

// What the nodes of a run must give (runtime/): every layer split over P nodes as P threads of
// this process, each request's prompt cut into steps as the protocol cuts it (RequestSteps:
// ubatches of 512, chunks of at most C tokens), then n generated greedily. With several
// requests they are computed at once: each node is one Runner, which one request's
// step at a time holds, and a step gives it up while it waits for the others' partial sums at an all-reduce (as a
// node's compute side does), so the requests' steps interleave at every all-reduce. With reload, after
// every step each node's state is saved and taken on by a new one (reload above). With yield, a step also
// lets its node go mid-graph after every o.yield ops (CpuTurn), on a backend of its own.
bool gen_split(const CheckOptions &o)
{
	const int P = o.split, C = (int)o.prompts.size();
	const int n_ctx = 2048;		// a node's (runtime/run_plan.h)
	SplitStage sg(o, 0, false);
	if (o.graph_cap_mib >= 0)
		for (auto &r : sg.r)
			r->graph_cap = (size_t)(o.graph_cap_mib * 1048576);
	for (const auto &pr : o.prompts)
		if ((int)pr.size() + o.n_gen > n_ctx)
			throw std::invalid_argument(std::format("a prompt of {} tokens and {} generated exceed the context",
			                                        pr.size(), o.n_gen));
	const int V = sg.m[0]->hp.n_vocab;
	if (o.yield > 0 && sg.threads != 1)
		throw std::invalid_argument(std::format("--yield: a node's threads 1 (-t {} for --split {})", P, P));
	std::vector<std::mutex> cpu(P);		// a node's Runner: one step at a time
	std::vector<std::atomic<uint64_t>> taken(P);	// times a node's Runner was taken
	std::atomic<uint64_t> gave{ 0 }, others{ 0 };	// let go mid-graph; and another step had it meanwhile
	struct Yield : Communicator {
		LocalCommunicator ex;
		std::mutex &cpu;
		std::atomic<uint64_t> &taken;
		std::unique_lock<std::mutex> *held = nullptr;
		Yield(LocalSum &s, int r, std::mutex &c, std::atomic<uint64_t> &t) : ex(s, r), cpu(c), taken(t) {}
		bool sum(uint32_t number, std::vector<float> &v, size_t own) override
		{
			held->unlock();
			const bool on = ex.sum(number, v, own);
			held->lock();
			taken++;
			return on;
		}
		void hand_on(const std::vector<float> &h) override { ex.hand_on(h); }
		void give(std::vector<float> &&p) override { ex.give(std::move(p)); }
		bool handed_sum(std::vector<float> &v) override { return ex.handed_sum(v); }
	};
	struct Mid : CpuTurn {
		int every;
		uint64_t n = 0;
		std::unique_lock<std::mutex> *held = nullptr;
		std::atomic<uint64_t> &taken, &gave, &others;
		Mid(int e, std::atomic<uint64_t> &t, std::atomic<uint64_t> &g, std::atomic<uint64_t> &x)
			: every(e), taken(t), gave(g), others(x) {}
		bool wanted() override { return ++n % every == 0; }
		void give() override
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
	std::vector<std::vector<int32_t>> gen(C);
	std::vector<std::thread> th;
	for (int c = 0; c < C; c++)
		th.emplace_back([&, c] {
			const std::vector<int32_t> &prompt = o.prompts[c];
			LocalSum sum(P);
			std::vector<std::unique_ptr<KvCache>> kv;
			std::vector<std::unique_ptr<Yield>> ex;
			std::vector<std::unique_ptr<Mid>> mid;
			for (int k = 0; k < P; k++) {
				{
					std::lock_guard<std::mutex> g(cpu[k]);
					kv.push_back(std::make_unique<KvCache>());
					kv[k]->init(*sg.m[k], sg.be[k], n_ctx);
				}
				ex.push_back(std::make_unique<Yield>(sum, k, cpu[k], taken[k]));
				mid.push_back(std::make_unique<Mid>(o.yield, taken[k], gave, others));
				if (o.yield > 0)
					mid[k]->be = cpu_backend(1);
			}
			std::vector<float> logits(V);
			auto step = [&](const int32_t *tokens, int T, bool final, bool again, const int32_t *next = nullptr,
					int next_T = 0) {
				std::vector<StepOutput> out(P);
				std::vector<std::thread> rk;
				for (int k = 0; k < P; k++)
					rk.emplace_back([&, k] {
						StepInput in{ tokens, nullptr, T, false };
						in.skip_head = !final;
						in.again = again;
						in.next = next;	// the next chunk's rows read ahead (StepJob::next)
						in.next_T = next_T;
						in.turn = o.yield > 0 ? mid[k].get() : nullptr;
						std::unique_lock<std::mutex> g(cpu[k]);
						taken[k]++;
						ex[k]->held = mid[k]->held = &g;
						sg.r[k]->step(*kv[k], in, out[k], ex[k].get());
					});
				for (auto &t : rk)
					t.join();
				if (o.reload)
					for (int k = 0; k < P; k++) {
						std::lock_guard<std::mutex> g(cpu[k]);
						reload(kv[k], *sg.m[k], sg.be[k], n_ctx);
					}
				if (final)
					for (int k = 0; k < P; k++) {
						std::lock_guard<std::mutex> g(cpu[k]);
						sg.head(k, out[k], logits);
					}
			};
			// the steps, and whether each is followed by one of as many tokens, as a node is told (StepJob::again)
			const RequestSteps steps((int)prompt.size(), o.chunk_len, o.n_gen);
			const int last = steps.M() + o.n_gen - 2;
			for (int i = 0; i < steps.M(); i++)
				step(prompt.data() + steps.pos(i), steps.T(i), steps.final(i), i < last && steps.T(i + 1) == steps.T(i),
				     i + 1 < steps.M() ? prompt.data() + steps.pos(i + 1) : nullptr, i + 1 < steps.M() ? steps.T(i + 1) : 0);
			for (int g = 0; g < o.n_gen; g++) {
				const int32_t t = greedy(logits.data(), V);
				gen[c].push_back(t);
				if (g + 1 < o.n_gen)
					step(&t, 1, true, g + 2 < o.n_gen);
			}
			for (int k = 0; k < P; k++) {	// its graphs go with it
				std::lock_guard<std::mutex> g(cpu[k]);
				kv[k].reset();
				if (mid[k]->be)
					ggml_backend_free(mid[k]->be);
			}
		});
	for (auto &t : th)
		t.join();
	for (int k = 0; k < P; k++) {
		const GraphStats g = sg.r[k]->graph_stats();
		if (g.kept || g.bytes)
			throw std::logic_error(std::format("node {}: {} graphs ({} bytes) kept after every state went",
			                                   k, g.kept, g.bytes));
	}
	const GraphStats g0 = sg.r[0]->graph_stats();
	std::println("node 0's graphs: {} built, {} kept ones run again, {} evicted, at most {:.1f} MiB kept", g0.built, g0.again,
	             g0.evicted, g0.most / 1048576.0);
	if (o.yield > 0)
		std::println("the nodes let go mid-graph {} times, another request's step had the node meanwhile {} times",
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
		             o.prompts[c].size(), RequestSteps((int)o.prompts[c].size(), o.chunk_len, o.n_gen).M(), o.chunk_len, o.n_gen);
	}
	return true;
}

}	// namespace experiments
