#include "check.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <vector>

#include "ggml-cpu.h"
#include "model.h"
#include "util.h"

namespace {

bool exists(const std::string &path)
{
	return access(path.c_str(), F_OK) == 0;
}

struct RefStep {
	std::string dir;
	std::map<std::string, int64_t> numel;

	void open(const std::string &d)
	{
		dir = d;
		FILE *f = fopen((d + "/index.txt").c_str(), "r");
		if (!f)
			die("no %s/index.txt", d.c_str());
		char line[512];
		while (fgets(line, sizeof(line), f)) {		// "<name, may contain spaces> ne0 ne1 ne2 ne3"
			std::string l(line);
			while (!l.empty() && (l.back() == '\n' || l.back() == ' '))
				l.pop_back();
			int64_t ne = 1;
			for (int i = 0; i < 4; i++) {
				size_t sp = l.rfind(' ');
				if (sp == std::string::npos)
					die("bad line in %s/index.txt: %s", d.c_str(), line);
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
		if (!f || fread(v.data(), sizeof(float), v.size(), f) != v.size())
			die("cannot read %s/%s.f32", dir.c_str(), name.c_str());
		fclose(f);
		return true;
	}
};

// <dir>/tokens.txt: "prompt id id ...", then one line per generated token starting with its id
void read_tokens(const std::string &dir, std::vector<int32_t> &prompt, std::vector<int32_t> &gen)
{
	FILE *f = fopen((dir + "/tokens.txt").c_str(), "r");
	if (!f)
		die("no %s/tokens.txt", dir.c_str());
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
		die("%s/tokens.txt has no prompt", dir.c_str());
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
double compare(const RefStep &ref, const std::vector<Probe> &probes, bool verbose)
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
			printf("  %-24s rel %.2e\n", p.name.c_str(), rel);
		if (!(rel <= worst)) {
			worst = rel;
			worst_name = p.name;
		}
		n++;
	}
	printf("  %d tensors compared in %s, worst rel %.2e %s\n", n, ref.dir.c_str(), worst, worst_name.c_str());
	return worst;
}

ggml_backend_t cpu_backend(int threads)
{
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, threads);
	return be;
}

} // namespace

bool check_ref(const CheckOpts &o)
{
	std::vector<int32_t> prompt, gen;
	read_tokens(o.dir, prompt, gen);
	Model m;
	m.load(o.model, Part{}, o.private_mem);
	ggml_backend_t be = cpu_backend(o.threads);
	State st;
	st.init(m, be, std::max<int>(2048, prompt.size() + gen.size()));
	Runner r(m, be);
	const int V = m.hp.n_vocab;
	printf("%s weights: %.2f GiB, %.2f repacked, %.2f mapped, %.2f private; prompt %zu tokens, %zu reference tokens\n",
	       o.private_mem ? "node-mode" : "mmap-mode", m.w.bytes / 1073741824.0, m.w.repacked / 1073741824.0,
	       m.w.mapped / 1073741824.0, m.w.priv / 1073741824.0, prompt.size(), gen.size());

	double worst = 0;
	StepOut out;
	// the prompt in pieces of UBATCH tokens, as llama.cpp; with a long prompt the reference keeps
	// no prefill tensors (dump-ref --from-step 1), only those of the decode steps
	const bool has_step0 = exists(o.dir + "/step0/index.txt");
	int last = 0;
	for (size_t b0 = 0; b0 < prompt.size(); b0 += UBATCH) {
		last = (int)std::min<size_t>(UBATCH, prompt.size() - b0);
		r.probes = has_step0 && b0 + last == prompt.size();
		r.step(st, { prompt.data() + b0, nullptr, last, true }, out);
	}
	if (has_step0) {
		RefStep s0;
		s0.open(o.dir + "/step0");
		printf("prefill:\n");
		worst = fmax(worst, compare(s0, r.out_probes, false));
	}
	int match = 0, first_miss = -1;
	int tok = greedy(out.logits.data() + (size_t)V * (last - 1), V);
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
		r.step(st, { &t, nullptr, 1, false }, out);
		if (r.probes) {
			RefStep sk;
			sk.open(sdir);
			printf("decode step %zu:\n", k + 1);
			worst = fmax(worst, compare(sk, r.out_probes, getenv("SWARM_CHECK_VERBOSE") != nullptr));
		}
		tok = greedy(out.logits.data(), V);
	}
	printf("greedy tokens: %d of %zu match the reference", match, gen.size());
	if (first_miss >= 0)
		printf(", first difference at %d", first_miss);
	bool ok = worst == 0 && match == (int)gen.size();
	printf("\n%s\n", ok ? "PASS: bit for bit" : "FAIL");
	return ok;
}

bool check_layerwise(const CheckOpts &o)
{
	std::vector<int32_t> prompt, gen;
	read_tokens(o.dir, prompt, gen);
	Model m;
	m.load(o.model, Part{}, o.private_mem);
	ggml_backend_t be = cpu_backend(o.threads);
	State st;
	st.init(m, be, m.hp.qsa_budget);
	Runner r(m, be);
	RefStep ref;
	ref.open(o.dir + "/step0");
	const int T = prompt.size(), L = m.hp.n_layer, last = m.last;
	std::vector<float> in, want;
	StepOut out;
	double worst = 0;
	int worst_l = -1;
	for (int il = 0; il < L; il++) {
		// run layer il alone: the layer range of the loaded model, narrowed
		m.first = m.last = il;
		m.has_embd = il == 0;
		m.has_head = false;
		if (il > 0 && !ref.load(strf("l_last-%d", il - 1), in))
			die("no reference input for layer %d", il);
		st.clear();
		r.step(st, { prompt.data(), il > 0 ? in.data() : nullptr, T, false }, out);
		ref.load(strf("l_last-%d", il), want);
		double rel = rel_error(out.hidden, want);
		printf("  layer %2d (%s): rel %.2e\n", il, m.hp.is_recurrent(il) ? "deltanet" : "qsa", rel);
		if (rel > worst) {
			worst = rel;
			worst_l = il;
		}
	}
	m.first = 0;
	m.last = last;
	if (worst == 0)
		printf("layer by layer: every layer exact\nPASS: bit for bit\n");
	else
		printf("layer by layer: worst rel %.2e at layer %d\nFAIL\n", worst, worst_l);
	return worst == 0;
}
