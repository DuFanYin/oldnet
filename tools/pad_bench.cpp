// pad-bench: one shard's steps, computed as a node computes them, with its device's time charged
// (model/run/pad.h, docs/compute.md): what a step's time is made of, and how it changes with what else runs on the
// host. The all-reduces return at once (or after --ar-us), so only computing is measured; the numbers are not a real
// run's.
//
//   pad-bench --model M --layout G P --shard S [--prompt N] [--steps N]
//             [--pad OPS SW GBS --cache-kib KIB] [--storage MBS MS]
//             [--settle-spin] [--start-at NS] [--ar-us US] [--graph-cap MIB] [--n-ctx N] [--layers A-B]
//             [--ops FILE [--meter FILE]] [--graphs FILE] [--costs FILE]
//   pad-bench --model M --layout G P --calibrate [--cols N]
//
// --calibrate: the products' costs (model/run/pad.h, MatmulCosts) of every shard of the layout, then the other ops'
// (OpCosts), for steps of up to N tokens (8 unless given), measured once on the CPU it runs on, as the plan's lines
// (runtime/run_plan.h) on stdout: experiments.run's, made before a run's nodes start, for every node alike. Of each
// kind of weights the layout's shards hold (their union) only the largest matrix is read; the other ops are
// measured on the steps of a shard of each stage (op_samples). What it measured, where (the CPU, how busy its core's
// other thread was meanwhile) and in how long go to stderr.
// --pad, --cache-kib, --storage: the device's numbers, as the plan's pad, cache_kib, storage_mbs and
// storage_ms lines (runtime/run_plan.h; experiments.run writes them from src/emulator/devices.py).
// The products' costs calibrated (CpuPad::calibrate, for steps of up to 8 tokens), and the other ops' (on the
// shard's own steps, as --calibrate's), go to stderr, with how busy the other thread of the core it ran on was
// meanwhile; or with --costs, the tables in FILE (--calibrate's lines), as a run's nodes take them from the plan.
// The shard's layers are its stage's as the runtime divides them (runtime/node/budget.h), or A-B (--layers); its state
// holds --n-ctx positions (default: the prompt's and the steps'). The model's metadata is dropped before the shard loads,
// as a node drops it.
// --settle-spin: waiting until the work is due by spinning (the thread never idle).
// --start-at: CLOCK_MONOTONIC ns to start the first step at (every node's clock is the host's), so
// that several of them step at once. --graph-cap: the Runner's cap on the graphs it keeps (runner.h).
// --ops: each op of each step to FILE, as it was charged (model/run/pad.h, OpTrace), tab separated: its bytes (a
// product's weights read, another op's touched) and of them those not in the cache, host CPU, wall clock and
// overhead, the device's compute and its time charged,
// and with --meter the bytes the counter in that file (resctrl's mbm_total_bytes of the process's group) went
// up by over the op.
// --graphs: after each step, each graph kept, tab separated: its key (model/run/graph_cache.h), its nodes, its
// metadata's bytes and its buffer's, and what the budget charges for them, the same graph built and sized as the
// budget measures it (model/cost/graph_sizes.h: a Runner sizing graphs on the model's metadata, the step done again
// from the same position, with every count of the node's experts a token; after the run, the model's metadata read
// again); and the head's graph, kept apart, once built (place -2). Each is to be the same.
// One line a step on stdout (tab separated, a header first): its times and padding, a hash of what it
// gave, the graphs kept after it (how many, their bytes), the graphs built and run again so far, the
// process's heap in use (malloc's: its arena and its mapped blocks), the reads from the device's storage
// (the table rows: reads, bytes, the device's time for them, the CPU they took on the host, not padded), of
// the ops' memory time what is beyond their compute (the device waiting on its memory); the most so far of
// the Runner's scratch, of a graph built to be kept and not kept, and of ggml's work buffer (GraphStats); and
// after a decode step the wall clock of the shard's rows of the head on a token's input (Runner::head: every
// shard computes them on the last stage's input of a decode step; head_ns, 0 after a chunk); of the reads from the
// storage, those of the next chunk's rows read ahead (a prompt's chunk followed by another, as a node of stage 0 is
// told: StepJob::next) and the device's time waiting for such a read where its rows are used.
// While a node sleeps, its CPU must not idle, or the core clocks down and its CPU work after a
// sleep is measured slow: run a burner at the lowest priority on it, in a cgroup with cpu.idle 1
// beside the nodes' (src/emulator/cgroup.py, burners_on).
#include <fcntl.h>
#include <malloc.h>
#include <unistd.h>
#include <sys/resource.h>
#include <time.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "base/clock.h"
#include "base/util.h"
#include "ggml-cpu.h"
#include "model/graph/built.h"
#include "model/gguf_model.h"
#include "model/run/cpu_backend.h"
#include "model/run/graph_cache.h"
#include "model/model.h"
#include "model/cost/graph_sizes.h"
#include "model/run/runner.h"
#include "runtime/node/budget.h"

using namespace base;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace {

constexpr int CHUNK = 8;	// a prompt's steps: chunks of 8 tokens, as the settings' chunk_len

// --graphs: a graph kept after step s (from n_past, of T tokens): its key, nodes, metadata and buffer
struct KeptLine {
	int s = -1, n_past = 0, T = 0;
	GraphKey k{};
	int nodes = 0;
	size_t meta = 0, buffer = 0;
};

// Each graph kept, and the head's (if built), with what the budget measures of it (model/cost/graph_sizes.h): the
// model shard described on the model's metadata, each step done again from its position by a Runner sizing graphs
// (every count of the node's experts a token, with the head's input as the steps had it), once for each step whose
// graphs kept it has not sized yet
void measured_graphs(FILE *f, const std::string &path, const ShardSpec &spec, const Model &m, int n_ctx,
		     const std::vector<KeptLine> &kept, const KeptLine &head)
{
	GgufModel g;
	g.open(path);
	Model dry;
	dry.describe(g, spec);
	ggml_backend_t be = ggml_backend_cpu_init();
	std::map<std::tuple<int, int, int, int, int, int, int>, std::pair<uint64_t, uint64_t>> sized;
	auto key = [](const GraphKey &k) { return std::make_tuple(k.T, k.n_kv, k.n_pool, k.n_new, k.place, k.mx, k.flags); };
	{
		SequenceState st;
		st.init(dry, nullptr, n_ctx);
		Runner r(dry, be);
		const int mx_most = std::min(dry.hp.n_used, (int)dry.shard.n_exp);
		for (const KeptLine &l : kept) {
			if (sized.count(key(l.k)))
				continue;
			Sizing z;
			r.sizing = &z;
			for (z.mx = 0; z.mx <= mx_most; z.mx++)
				sized_step(r, st, l.n_past, l.T, false);
			r.sizing = nullptr;
			for (const SizedGraph &x : z.graphs)
				sized[std::make_tuple(x.T, x.n_kv, x.n_pool, x.n_new, x.place, x.mx, x.flags)] = { x.meta, x.buffer };
		}
	}
	auto line = [&](const KeptLine &l, uint64_t meta, uint64_t buffer) {
		fprintf(f, "%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%zu\t%zu\t%llu\t%llu\n", l.s, l.k.T, l.k.n_kv, l.k.n_pool, l.k.n_new,
			l.k.place, l.k.mx, l.k.flags, l.nodes, l.meta, l.buffer, (unsigned long long)meta, (unsigned long long)buffer);
	};
	for (const KeptLine &l : kept) {
		auto it = sized.find(key(l.k));
		if (it == sized.end())
			die("--graphs: a graph kept (place %d, mx %d) the steps done again did not build", l.k.place, l.k.mx);
		line(l, it->second.first, it->second.second);
	}
	if (head.s >= 0) {	// the shard's rows of the head, as the budget sizes them
		Model hm;
		hm.describe(g, ShardSpec{ -1, -1, m.shard.head_lo, m.shard.head_hi, 1, 0 });
		Sizing z;
		{
			Runner r(hm, be);
			r.sizing = &z;
			std::vector<float> logits;
			r.head(nullptr, head.T, logits);
		}
		line(head, z.graphs.at(0).meta, z.graphs.at(0).buffer);
	}
	ggml_backend_free(be);
}

// an all-reduce: its time (ar_ns), and a value as if each node gave this one's partial sum (its own share standing
// for each node's, the rest for the sum). The partial sum is copied to a buffer kept for the next (a node's values
// are its budget's; here they take no more of the heap than the largest)
struct Wait : Communicator {
	int P = 1;
	uint64_t ar_ns = 0;
	std::vector<float> p;
	bool sum(uint32_t, std::vector<float> &v, size_t own) override
	{
		if (ar_ns)
			sleep_ns(ar_ns);
		if (own) {
			p.assign(v.begin(), v.end());
			v.resize((size_t)P * own + (p.size() - own));
			for (int r = 0; r < P; r++)
				std::copy_n(p.begin(), own, v.begin() + (long)((size_t)r * own));
			std::copy(p.begin() + (long)own, p.end(), v.begin() + (long)((size_t)P * own));
		}
		return true;
	}
};

uint64_t process_cpu_ns()
{
	rusage ru;
	getrusage(RUSAGE_SELF, &ru);
	return (uint64_t)(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) * 1000000000ull +
	       (uint64_t)(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1000ull;
}

uint64_t fnv(const std::vector<float> &v)
{
	uint64_t h = 1469598103934665603ull;
	for (float x : v) {
		uint32_t w;
		memcpy(&w, &x, sizeof(w));
		h = (h ^ w) * 1099511628211ull;
	}
	return h;
}

constexpr int RUNS = 3;		// the ops' costs: the least of so many runs of the same steps

// The ops' samples (OpSamples: CpuPad's samples set, nothing charged, nothing slept) of steps of m as a node computes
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
	std::vector<float> hidden((size_t)m.shard.shard_hparams.n_embd * m.shard.shard_hparams.hc * cols);
	uint32_t x = 12345;
	for (float &v : hidden) {
		x = x * 1664525u + 1013904223u;
		v = ((x >> 8) / 16777216.0f - 0.5f) * 0.2f;
	}
	SequenceState st;
	st.init(m, be, n);
	Runner r(m, be);
	r.pad.dev.ops = 1;	// on: op by op
	Wait ex;
	ex.P = m.shard.P;
	StepOutput out;
	std::vector<float> logits;
	for (OpSamples &run : runs) {
		st.clear();
		r.pad.samples = &run;
		int done = 0;
		for (int T : Ts) {
			StepInput in;
			in.tokens = tokens.data() + done;
			in.hidden = m.shard.has_embd ? nullptr : hidden.data();
			in.T = T;
			in.again = true;	// run again in the next run
			r.step(st, in, out, m.shard.P > 1 ? &ex : nullptr);
			if (T == 1)
				r.head(out.head_input.empty() ? hidden.data() : out.head_input.data(), 1, logits);
			done += T;
		}
		r.pad.samples = nullptr;
	}
}

// --calibrate, after the products: the other ops' costs (OpCosts) for steps of up to cols tokens, on a shard of each
// stage (its first: every rank's ops are of the same kinds), loaded as its node loads it (op_samples, RUNS runs; over_cpu
// the products', MatmulCosts::over); the plan's lines out
int ops(const std::string &path, const Hparams &hp, const Stages &st, int P, int cols, uint64_t over_cpu)
{
	const uint64_t t0 = device_ns();
	CpuBackend cpu(1);
	SiblingLoad sib;
	sib.start();
	std::vector<OpSamples> runs(RUNS);
	for (int g = 0; g < st.G(); g++) {
		Model m;
		if (!m.load(path, shard_spec(st, P, g, 0, hp.n_vocab), true))
			die("stage %d's first shard not loaded", g);
		op_samples(m, cpu.be, cols, runs);
	}
	const std::string where = sib.line();
	const OpCosts t = OpSamples::least(runs, cols, over_cpu);
	for (const std::string &l : t.lines())
		printf("%s\n", l.c_str());
	fprintf(stderr, "ops of a shard of each of the %d stages: %zu kinds, measured in %.2f s on %s: %s\n", st.G(),
		t.kinds.size(), (device_ns() - t0) / 1e9, where.c_str(), t.str().c_str());
	return 0;
}

// --calibrate: every shard's kinds of weights, as their nodes would load them (Weights::placed), the largest
// matrix of each kind read (into its node's buffer type), the kinds measured; the plan's lines out
MatmulCosts products(GgufModel &g, const Hparams &hp, const Stages &st, int P, int cols)
{
	const int G = st.G();
	const uint64_t t0 = device_ns();
	struct Rep {
		int shard = -1;
		std::string name;
		size_t bytes = 0;	// a matrix's
	};
	std::map<std::tuple<int, std::string, int64_t, bool>, Rep> kinds;
	auto spec_of = [&](int s) { return shard_spec(st, P, s / P, s % P, hp.n_vocab); };
	for (int s = 0; s < G * P; s++)
		for (const PlacedTensor &w : Weights::placed(g, shard_weight_spec(hp, spec_of(s), true))) {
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
		WeightSpec spec = shard_weight_spec(hp, spec_of(s), true);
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
	const MatmulCosts costs = MatmulCosts::measure(be, reps, cols, hp.n_used);
	const std::string where = sib.line();
	if (costs.kinds.size() != kinds.size())
		die("%zu kinds of weights in the layout's shards, %zu measured", kinds.size(), costs.kinds.size());
	for (const std::string &l : costs.lines())
		printf("%s\n", l.c_str());
	fprintf(stderr, "products of the %d shards of %d x %d: %zu kinds, %.1f MiB of weights read in %.2f s, measured in "
		"%.2f s on %s: %s\n", G * P, G, P, costs.kinds.size(), read / 1048576.0, (t1 - t0) / 1e9, (device_ns() - t1) / 1e9,
		where.c_str(), costs.str().c_str());
	return costs;
}

} // namespace

int main(int argc, char **argv)
{
	std::string model;
	int G = 14, P = 16, shard = 0, n_prompt = 16, n_steps = 32;
	Device dev;
	double cache_kib = 0;
	bool settle_spin = false;
	uint64_t start_at = 0, ar_ns = 0;
	double graph_cap_mib = -1;
	std::string ops_path, meter_path, graphs_path, costs_path;
	int n_ctx = 0, la = -1, lb = -1;
	bool calibrate = false;
	int cols = 8;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		auto next = [&]() -> const char * {
			if (i + 1 >= argc)
				die("%s needs a value", a.c_str());
			return argv[++i];
		};
		if (a == "--model")
			model = next();
		else if (a == "--layout") {
			G = atoi(next());
			P = atoi(next());
		} else if (a == "--shard")
			shard = atoi(next());
		else if (a == "--prompt")
			n_prompt = atoi(next());
		else if (a == "--steps")
			n_steps = atoi(next());
		else if (a == "--pad") {
			dev.ops = atof(next());
			dev.sw = atof(next());
			dev.gbs = atof(next());
		} else if (a == "--cache-kib")
			cache_kib = atof(next());
		else if (a == "--storage") {
			dev.storage.mbs = atof(next());
			dev.storage.ms = atof(next());
		} else if (a == "--settle-spin")
			settle_spin = true;
		else if (a == "--start-at")
			start_at = strtoull(next(), nullptr, 10);
		else if (a == "--ar-us")
			ar_ns = strtoull(next(), nullptr, 10) * 1000;
		else if (a == "--graph-cap")
			graph_cap_mib = atof(next());
		else if (a == "--ops")
			ops_path = next();
		else if (a == "--meter")
			meter_path = next();
		else if (a == "--graphs")
			graphs_path = next();
		else if (a == "--n-ctx")
			n_ctx = atoi(next());
		else if (a == "--layers") {
			if (sscanf(next(), "%d-%d", &la, &lb) != 2 || la < 0 || lb < la)
				die("--layers A-B");
		} else if (a == "--calibrate")
			calibrate = true;
		else if (a == "--costs")
			costs_path = next();
		else if (a == "--cols")
			cols = atoi(next());
		else
			die("unknown option %s", a.c_str());
	}
	if (model.empty())
		die("--model is needed");
	dev.cache = (size_t)(cache_kib * 1024);
	if (dev.padded() && !(dev.cache > 0 && dev.gbs > 0))
		die("--pad needs the device's bandwidth and --cache-kib (each above 0)");

	if (n_ctx <= 0)
		n_ctx = n_prompt + n_steps + 1;
	ShardSpec spec;
	Hparams hp;
	Stages stages;
	MatmulCosts made;	// --calibrate's
	{	// the model's metadata, gone before the shard loads
		GgufModel g;
		g.open(model);
		hp.load(g);
		Settings set;
		set.n_ctx = n_ctx;
		const Budget b = layout_budget(g, ring_layout(G, P, G * P, 1, 0), Link{}, set,
					       graph_cap_mib < 0 ? -1 : (int64_t)(graph_cap_mib * 1048576), 0);
		stages = b.stages;
		if (calibrate)
			made = products(g, hp, b.stages, P, cols);
		spec = shard_spec(b.stages, P, shard / P, shard % P, hp.n_vocab);
		if (la >= 0) {
			if (lb >= hp.n_layer)
				die("--layers %d-%d of %d", la, lb, hp.n_layer);
			spec.first = la;
			spec.last = lb;	// (its rows of the head the shard's)
		}
	}
	malloc_trim(0);
	if (calibrate)
		return ops(model, hp, stages, P, cols, made.over);

	const uint64_t l0 = device_ns();
	Model m;
	m.load(model, spec, true);
	malloc_trim(0);
	CpuBackend cpu(1);
	ggml_backend_t be = cpu.be;
	SequenceState st;
	st.init(m, be, n_ctx);
	Runner r(m, be);
	r.pad.dev = dev;
	r.pad.settle_spin = settle_spin;
	if (dev.padded() && !costs_path.empty()) {	// the tables a run's nodes take from the plan
		FILE *cf = fopen(costs_path.c_str(), "r");
		if (!cf)
			die("cannot read %s", costs_path.c_str());
		std::vector<std::string> mm, oo;
		char buf[1 << 16];
		while (fgets(buf, sizeof(buf), cf)) {
			std::string l = buf;
			while (!l.empty() && (l.back() == '\n' || l.back() == '\r'))
				l.pop_back();
			const std::string w = l.substr(0, l.find(' '));
			if (w == "products" || w == "product")
				mm.push_back(l);
			else if (w == "ops" || w == "op")
				oo.push_back(l);
		}
		fclose(cf);
		MatmulCosts mc;
		OpCosts oc;
		std::string why;
		if (!mc.parse(mm, why) || !oc.parse(oo, why))
			die("%s: %s", costs_path.c_str(), why.c_str());
		std::string wrong = r.pad.use(mc, CHUNK, hp.n_used);
		if (wrong.empty())
			wrong = r.pad.use(oc, CHUNK);
		if (!wrong.empty())
			die("%s: %s", costs_path.c_str(), wrong.c_str());
	} else if (dev.padded()) {
		const uint64_t c0 = device_ns();
		const std::string sib = r.pad.calibrate(be, 8, hp.n_used);
		fprintf(stderr, "products calibrated in %.2f s on %s: %s\n", (device_ns() - c0) / 1e9, sib.c_str(),
			r.pad.costs.str().c_str());
		const uint64_t o0 = device_ns();	// the other ops', on the shard's own steps (as --calibrate's)
		SiblingLoad os;
		os.start();
		std::vector<OpSamples> runs(RUNS);
		op_samples(m, be, CHUNK, runs);
		const std::string where = os.line();
		const std::string wrong = r.pad.use(OpSamples::least(runs, CHUNK, r.pad.costs.over), CHUNK);
		if (!wrong.empty())
			die("the ops' costs: %s", wrong.c_str());
		fprintf(stderr, "ops calibrated in %.2f s on %s: %s\n", (device_ns() - o0) / 1e9, where.c_str(),
			r.pad.op_costs.str().c_str());
	}
	if (graph_cap_mib >= 0)
		r.graph_cap = (size_t)(graph_cap_mib * 1048576);
	Wait ex;
	ex.P = spec.P;
	ex.ar_ns = ar_ns;
	FILE *ops = nullptr;
	std::vector<OpTrace> trace;
	if (!ops_path.empty()) {
		ops = fopen(ops_path.c_str(), "w");
		if (!ops)
			die("cannot write %s", ops_path.c_str());
		fprintf(ops, "step\ti\top\tname\tproduct\tbytes\tcold\tcpu_ns\twall_ns\tover_ns\tcompute_ns\tdevice_ns\tmoved\tinstr\n");
		r.pad.trace = &trace;
	}
	FILE *graphs = nullptr;
	if (!graphs_path.empty()) {
		graphs = fopen(graphs_path.c_str(), "w");
		if (!graphs)
			die("cannot write %s", graphs_path.c_str());
		fprintf(graphs, "step\tT\tn_kv\tn_pool\tn_new\tplace\tmx\tflags\tnodes\tmeta\tbuffer\tmeasured_meta\tmeasured_buffer\n");
	}
	if (!meter_path.empty()) {
		const int fd = open(meter_path.c_str(), O_RDONLY);
		if (fd < 0)
			die("cannot read %s", meter_path.c_str());
		r.pad.meter = [fd] {
			char b[32] = {};
			if (pread(fd, b, sizeof(b) - 1, 0) <= 0)
				die("cannot read the meter");
			return (uint64_t)strtoull(b, nullptr, 10);
		};
	}
	fprintf(stderr,
		"shard %d (layers %d-%d, rank %d of %d, head rows %lld-%lld): %.3f GiB, and %.3f GiB of tables read by rows, "
		"loaded in %.1f s\n",
		shard, spec.first, spec.last, spec.rank, spec.P, (long long)spec.head_lo, (long long)spec.head_hi,
		m.w.bytes / 1073741824.0, m.table_bytes() / 1073741824.0, (device_ns() - l0) / 1e9);

	// the same inputs every run: token ids, and the hidden state of a node before
	const int E = m.shard.shard_hparams.n_embd, HC = m.shard.shard_hparams.hc;
	std::vector<int32_t> tokens(n_prompt + n_steps);
	for (size_t i = 0; i < tokens.size(); i++)
		tokens[i] = (int32_t)((i * 7919 + 13) % (uint64_t)hp.n_vocab);
	std::vector<float> hidden((size_t)E * HC * 8);
	uint32_t x = 12345;
	for (float &v : hidden) {
		x = x * 1664525u + 1013904223u;
		v = ((x >> 8) / 16777216.0f - 0.5f) * 0.2f;
	}

	if (start_at) {
		const uint64_t now = device_ns();
		if (start_at > now)
			sleep_ns(start_at - now);
		else
			fprintf(stderr, "started %.3f s late\n", (now - start_at) / 1e9);
	}
	printf("step\tT\twall_ns\tthread_cpu_ns\tprocess_cpu_ns\tcompute_ns\tbuild_ns\tgraphs\tmem_ns\tpad_ns\tmm_bytes\t"
	       "slept_ns\tlate_ns\tcold_ops\tcold_bytes\tpad_ops_ns\thash\tkept\tkept_bytes\tbuilt\tagain\tevicted\theap_bytes\t"
	       "storage_ops\tstorage_bytes\tstorage_ns\tstorage_cpu_ns\tbound_ns\tscratch_most\trefused_most\twork_most\thead_ns\t"
	       "ahead_ops\tstorage_wait_ns\n");
	StepOutput out;
	std::vector<float> logits;
	int done = 0;
	std::vector<KeptLine> kept;	// --graphs: each step's graphs kept, and the head's
	KeptLine head_line;
	int head_T = 0;
	auto len = [&](int at) { return at < n_prompt ? std::min(CHUNK, n_prompt - at) : 1; };	// a step's tokens
	for (int s = 0; done < n_prompt + n_steps; s++) {
		const int T = len(done);
		StepInput in;
		in.tokens = tokens.data() + done;
		in.hidden = m.shard.has_embd ? nullptr : hidden.data();
		in.T = T;
		in.again = done + T < n_prompt + n_steps && len(done + T) == T;	// as a node is told (StepJob::again)
		if (done + T < n_prompt) {	// a prompt's next chunk (StepJob::next)
			in.next = tokens.data() + done + T;
			in.next_T = len(done + T);
		}
		const uint64_t w0 = device_ns(), c0 = thread_cpu_ns(), p0 = process_cpu_ns();
		r.step(st, in, out, spec.P > 1 ? &ex : nullptr);
		const uint64_t wall = device_ns() - w0, cpu = thread_cpu_ns() - c0, pcpu = process_cpu_ns() - p0;
		const PadCounts n = r.pad.n;
		const GraphStats gs = r.graph_stats();
		uint64_t head_ns = 0;	// the rows on the step's head input (the last stage's), or a stand-in of as many floats
		if (T == 1) {
			const uint64_t h0 = device_ns();
			r.head(out.head_input.empty() ? hidden.data() : out.head_input.data(), 1, logits);
			head_ns = device_ns() - h0;
		}
		const struct mallinfo2 mi = mallinfo2();
		printf("%d\t%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%016llx\t%zu\t%zu\t%llu\t%llu\t"
		       "%llu\t%zu\t%llu\t%llu\t%llu\t%llu\t%llu\t%zu\t%zu\t%zu\t%llu\t%llu\t%llu\n", s, T,
		       (unsigned long long)wall, (unsigned long long)cpu, (unsigned long long)pcpu,
		       (unsigned long long)out.times.compute, (unsigned long long)out.times.build, (unsigned long long)out.times.graphs,
		       (unsigned long long)n.mem_ns, (unsigned long long)n.pad_ns, (unsigned long long)n.mm_bytes,
		       (unsigned long long)n.slept_ns, (unsigned long long)n.late_ns, (unsigned long long)n.cold_ops,
		       (unsigned long long)n.cold_bytes, (unsigned long long)n.pad_ops_ns, (unsigned long long)fnv(out.head_input.empty() ? out.hidden : out.head_input),
		       gs.kept, gs.bytes, (unsigned long long)gs.built, (unsigned long long)gs.again, (unsigned long long)gs.evicted,
		       mi.uordblks + mi.hblkhd, (unsigned long long)n.storage_ops, (unsigned long long)n.storage_bytes,
		       (unsigned long long)n.storage_ns, (unsigned long long)n.storage_cpu_ns, (unsigned long long)n.bound_ns,
		       gs.scratch_most, gs.refused_most, gs.work_most, (unsigned long long)head_ns, (unsigned long long)n.ahead_ops,
		       (unsigned long long)n.storage_wait_ns);
		fflush(stdout);
		for (size_t i = 0; ops && i < trace.size(); i++) {
			const OpTrace &o = trace[i];
			fprintf(ops, "%d\t%zu\t%s\t%s\t%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\n", s, i,
				ggml_op_name((ggml_op)o.op), o.name.c_str(), o.product, (unsigned long long)o.bytes,
				(unsigned long long)o.cold, (unsigned long long)o.cpu, (unsigned long long)o.wall, (unsigned long long)o.over,
				(unsigned long long)o.compute, (unsigned long long)o.device, (unsigned long long)o.moved,
				(unsigned long long)o.instr);
		}
		trace.clear();
		if (graphs) {	// printed after the run, with what the budget measures of them
			r.each_kept([&](const GraphKey &k, const BuiltGraph &b) {
				kept.push_back({ s, done, T, k, ggml_graph_n_nodes(b.gf), b.mem.size(), b.bytes - b.mem.size() });
			});
			if (const BuiltGraph *b = r.head_graph(&head_T))
				head_line = { s, done, head_T, GraphKey{ 0, head_T, 0, 0, 0, -2, 0, 0 }, ggml_graph_n_nodes(b->gf),
					      b->mem.size(), b->bytes - b->mem.size() };
		}
		done += T;
	}
	if (graphs)
		measured_graphs(graphs, model, spec, m, n_ctx, kept, head_line);
	return 0;
}
