// pad-bench: one shard's steps, computed as a node computes them, with its device's time charged (model/run/pad.h):
// what a step's time is made of. The all-reduces return at once (or after --ar-us): only computing is measured.
//
//   pad-bench --model M --layout G P --shard S [--prompt N] [--steps N]
//             [--pad OPS SW GBS --cache-kib KIB --costs FILE] [--storage MBS ns_per_ms]
//             [--settle-spin] [--start-at NS] [--ar-us US] [--graph-cap MIB] [--n-ctx N] [--layers A-B]
//             [--ops FILE [--meter FILE]] [--graphs FILE]
//
// --pad, --cache-kib, --storage: the device, as the plan's lines (runtime/run_plan.h); --costs: the host's costs,
// calibrate's lines. --layers: the shard's layers (default: its stage's); --start-at: CLOCK_MONOTONIC ns of the first
// step, for several to step at once. --ops: each op as it was charged (OpTrace), with --meter the bytes a counter file
// went up by; --graphs: each graph kept and the budget's size of it, to be the same. stdout: a line a step, a header
// first (hash: of all the step gives, what the stage hands on and its partial sum of the handoff, or the head's input). A host CPU must not idle while its node sleeps (it clocks down): run a burner on it at the lowest priority.
#include <fcntl.h>
#include <malloc.h>
#include <unistd.h>
#include <sys/resource.h>
#include <time.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <memory>
#include <print>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "device/clock.h"
#include "device/shared_device.h"
#include "ggml-cpu.h"
#include "model/step/built.h"
#include "model/gguf_model.h"
#include "model/run/cpu_backend.h"
#include "model/run/graph_cache.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/costs/graph_sizes.h"
#include "model/run/runner.h"
#include "runtime/node/budget.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace experiments {

namespace {

constexpr int chunk = 8;	// a prompt's steps: chunks of 8 tokens, as the settings' chunk_len

// --graphs: a graph kept after step s (from n_past, of T tokens): its key, nodes, metadata and buffer
struct KeptLine {
	int s = -1, n_past = 0, T = 0;
	GraphKey k{};
	int nodes = 0;
	size_t meta = 0, buffer = 0;
};

// Each graph kept, and the head's (if built), with what the budget measures of it (model/costs/graph_sizes.h): the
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
		KvCache kv;
		kv.init(dry, nullptr, n_ctx);
		Runner r(dry, be);
		const int mx_most = std::min(dry.hp.n_used, (int)dry.shard.n_exp);
		for (const KeptLine &l : kept) {
			if (sized.count(key(l.k)))
				continue;
			Sizing z;
			r.sizing = &z;
			for (z.mx = 0; z.mx <= mx_most; z.mx++)
				sized_step(r, kv, l.n_past, l.T, false);
			r.sizing = nullptr;
			for (const SizedGraph &x : z.graphs)
				sized[std::make_tuple(x.T, x.n_kv, x.n_pool, x.n_new, x.place, x.mx, x.flags)] = { x.meta, x.buffer };
		}
	}
	auto line = [&](const KeptLine &l, uint64_t meta, uint64_t buffer) {
		std::println(f, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", l.s, l.k.T, l.k.n_kv, l.k.n_pool, l.k.n_new,
			l.k.place, l.k.mx, l.k.flags, l.nodes, l.meta, l.buffer, meta, buffer);
	};
	for (const KeptLine &l : kept) {
		auto it = sized.find(key(l.k));
		if (it == sized.end())
			throw std::logic_error(std::format("--graphs: a graph kept (place {}, mx {}) the steps done again did not build", l.k.place, l.k.mx));
		line(l, it->second.first, it->second.second);
	}
	if (head.s >= 0) {	// the shard's rows of the head, as the budget sizes them
		Model hm;
		hm.describe(g, ShardSpec{ -1, -1, m.shard.head_lo, m.shard.head_hi, 1, 0, {} });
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
	uint64_t handed_at = 0;	// when the step handed on (0: it did not: the last stage, one node a layer)
	std::vector<float> handoff;	// ... and its partial sum of the handoff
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
	// the handoff: given and not waited for; the stage before's sum, an all-reduce's time (its value as given: 0s)
	void hand_on(const std::vector<float> &) override { handed_at = device_ns(); }
	void give(std::vector<float> &&partial) override { handoff = std::move(partial); }
	bool handed_sum(std::vector<float> &) override
	{
		if (ar_ns)
			sleep_ns(ar_ns);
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

uint64_t fnv(const std::vector<float> &v, uint64_t h = 1469598103934665603ull)
{
	for (float x : v) {
		uint32_t w;
		memcpy(&w, &x, sizeof(w));
		h = (h ^ w) * 1099511628211ull;
	}
	return h;
}

} // namespace

}	// namespace experiments

using namespace experiments;

int main(int argc, char **argv)
try {
	std::string model;
	int G = 14, P = 16, shard = 0, n_prompt = 16, n_steps = 32;
	DeviceSpec dev;
	double cache_kib = 0;
	bool settle_spin = false;
	uint64_t start_at = 0, ar_ns = 0;
	double graph_cap_mib = -1;
	std::string ops_path, meter_path, graphs_path, costs_path;
	int n_ctx = 0, la = -1, lb = -1;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		auto next = [&]() -> const char * {
			if (i + 1 >= argc)
				throw std::invalid_argument(std::format("{} needs a value", a));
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
				throw std::invalid_argument("--layers A-B");
		} else if (a == "--costs")
			costs_path = next();
		else
			throw std::invalid_argument(std::format("unknown option {}", a));
	}
	if (model.empty())
		throw std::invalid_argument("--model is needed");
	dev.cache = (size_t)(cache_kib * 1024);
	if (dev.padded() && !(dev.cache > 0 && dev.gbs > 0 && !costs_path.empty()))
		throw std::invalid_argument("--pad needs the device's bandwidth, --cache-kib (each above 0) and --costs");

	if (n_ctx <= 0)
		n_ctx = n_prompt + n_steps + 1;
	ShardSpec spec;
	Hparams hp;
	{	// the model's metadata, gone before the shard loads
		GgufModel g;
		g.open(model);
		hp.load(g);
		Settings set;
		set.n_ctx = n_ctx;
		device::NetworkSpec net;	// the device's core, as a run's plan gives it (runtime/run_plan.h)
		net.core = dev.core;
		derive_times(set, net);	// the times that follow from the network, as a run's plan has them
		const ModelBudget b = layout_budget(g, block_layout(G, P, G * P, 1), net, set,
					       graph_cap_mib < 0 ? -1 : (int64_t)(graph_cap_mib * 1048576), device::Devices(dev));
		spec = shard_spec(b.stages(), P, shard / P, shard % P, hp.n_vocab);
		if (la >= 0) {
			if (lb >= hp.n_layer)
				throw std::invalid_argument(std::format("--layers {}-{} of {}", la, lb, hp.n_layer));
			spec.first = la;
			spec.last = lb;	// (its rows of the head the shard's)
		}
	}
	malloc_trim(0);

	const uint64_t l0 = device_ns();
	Model m;
	m.load(model, spec, true);
	malloc_trim(0);
	CpuBackend cpu(1);
	ggml_backend_t be = cpu.be;
	KvCache kv;
	kv.init(m, be, n_ctx);
	Runner r(m, be);
	r.pad.dev = dev;
	device::SharedDevice shared(device::CoreCosts{}, dev.storage);	// its storage, which only the steps' reads use
	r.pad.shared = &shared;
	r.pad.settle_spin = settle_spin;
	if (dev.padded()) {	// the tables a run's nodes take from the plan
		FILE *cf = fopen(costs_path.c_str(), "r");
		if (!cf)
			throw std::runtime_error(std::format("cannot read {}", costs_path));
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
			throw std::runtime_error(std::format("{}: {}", costs_path, why));
		std::string wrong = r.pad.use(mc, chunk, hp.n_used);
		if (wrong.empty())
			wrong = r.pad.use(oc, chunk);
		if (!wrong.empty())
			throw std::runtime_error(std::format("{}: {}", costs_path, wrong));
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
			throw std::runtime_error(std::format("cannot write {}", ops_path));
		std::println(ops, "step\ti\top\tname\tproduct\tbytes\tcold\tcpu_ns\twall_ns\tover_ns\tcompute_ns\tdevice_ns\tmoved\tinstr");
		r.pad.trace = &trace;
	}
	FILE *graphs = nullptr;
	if (!graphs_path.empty()) {
		graphs = fopen(graphs_path.c_str(), "w");
		if (!graphs)
			throw std::runtime_error(std::format("cannot write {}", graphs_path));
		std::println(graphs, "step\tT\tn_kv\tn_pool\tn_new\tplace\tmx\tflags\tnodes\tmeta\tbuffer\tmeasured_meta\tmeasured_buffer");
	}
	if (!meter_path.empty()) {
		const int fd = open(meter_path.c_str(), O_RDONLY);
		if (fd < 0)
			throw std::runtime_error(std::format("cannot read {}", meter_path));
		r.pad.meter = [fd] {
			char b[32] = {};
			if (pread(fd, b, sizeof(b) - 1, 0) <= 0)
				throw std::runtime_error("cannot read the meter");
			return (uint64_t)strtoull(b, nullptr, 10);
		};
	}
	std::println(stderr, "shard {} (layers {}-{}, rank {} of {}, head rows {}-{}): {:.3f} GiB, and {:.3f} GiB of tables read by rows, "
		"loaded in {:.1f} s",
		shard, spec.first, spec.last, spec.rank, spec.P, spec.head_lo, spec.head_hi,
		m.w.bytes / 1073741824.0, m.table_bytes() / 1073741824.0, (device_ns() - l0) / 1e9);

	// the same inputs every run: token ids, and the hidden state of a node before
	std::vector<int32_t> tokens(n_prompt + n_steps);
	for (size_t i = 0; i < tokens.size(); i++)
		tokens[i] = (int32_t)((i * 7919 + 13) % (uint64_t)hp.n_vocab);
	std::vector<float> hidden((size_t)handed_floats(m.shard.shard_hparams, m.shard.P) * 8);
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
			std::println(stderr, "started {:.3f} s late", (now - start_at) / 1e9);
	}
	std::println("step\tT\twall_ns\tthread_cpu_ns\tprocess_cpu_ns\tcompute_ns\tbuild_ns\tgraphs\tmem_ns\tpad_ns\tmm_bytes\t"
	       "slept_ns\tlate_ns\tcold_ops\tcold_bytes\tpad_ops_ns\thash\tkept\tkept_bytes\tbuilt\tagain\tevicted\theap_bytes\t"
	       "storage_ops\tstorage_bytes\tstorage_ns\tstorage_cpu_ns\tbound_ns\tscratch_most\trefused_most\twork_most\thead_ns\t"
	       "ahead_ops\tstorage_wait_ns\thanded_ns");
	StepOutput out;
	std::vector<float> logits;
	int done = 0;
	std::vector<KeptLine> kept;	// --graphs: each step's graphs kept, and the head's
	KeptLine head_line;
	int head_T = 0;
	auto len = [&](int at) { return at < n_prompt ? std::min(chunk, n_prompt - at) : 1; };	// a step's tokens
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
		ex.handed_at = 0;
		const uint64_t w0 = device_ns(), c0 = thread_cpu_ns(), p0 = process_cpu_ns();
		r.step(kv, in, out, spec.P > 1 ? &ex : nullptr);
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
		std::println("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:016x}\t{}\t{}\t{}\t{}\t"
		       "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", s, T,
		       wall, cpu, pcpu,
		       out.times.compute, out.times.build, out.times.graphs,
		       n.mem_ns, n.pad_ns, n.mm_bytes,
		       n.slept_ns, n.late_ns, n.cold_ops,
		       n.cold_bytes, n.pad_ops_ns, fnv(ex.handoff, fnv(out.head_input.empty() ? out.hidden : out.head_input)),
		       gs.kept, gs.bytes, gs.built, gs.again, gs.evicted,
		       mi.uordblks + mi.hblkhd, n.storage_ops, n.storage_bytes,
		       n.storage_ns, n.storage_cpu_ns, n.bound_ns,
		       gs.scratch_most, gs.refused_most, gs.work_most, head_ns, n.ahead_ops,
		       n.storage_wait_ns, ex.handed_at ? ex.handed_at - w0 : 0);
		fflush(stdout);
		for (size_t i = 0; ops && i < trace.size(); i++) {
			const OpTrace &o = trace[i];
			std::println(ops, "{}\t{}\t{}\t{}\t{:d}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", s, i,
				ggml_op_name((ggml_op)o.op), o.name, o.product, o.bytes,
				o.cold, o.cpu, o.wall, o.over,
				o.compute, o.device, o.moved,
				o.instr);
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
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
