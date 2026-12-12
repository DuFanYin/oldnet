// pad-bench: one shard's steps, computed as a node computes them, with its device's time charged
// (model/pad.h, docs/compute.md): what a step's time is made of, and how it changes with what else runs on
// the host. The all-reduces return at once (or after --ar-us), so only computing is measured; the numbers
// are not a real run's.
//
//   pad-bench --model M --layout G P --shard S [--prompt N] [--steps N]
//             [--pad OPS SW GBS --cache-kib KIB] [--storage MBS MS]
//             [--settle-spin] [--start-at NS] [--ar-us US] [--graph-cap MIB] [--ops FILE [--meter FILE]]
//
// --pad, --cache-kib, --storage: the device's numbers, as the plan's pad, cache_kib, storage_mbs and
// storage_ms lines (runtime/plan.h; experiments.run writes them from emulator/devices.py).
// The products' costs calibrated (CpuPad::calibrate, for steps of up to 8 tokens) go to stderr.
// --settle-spin: waiting until the work is due by spinning (the thread never idle).
// --start-at: CLOCK_MONOTONIC ns to start the first step at (every node's clock is the host's), so
// that several of them step at once. --graph-cap: the Runner's cap on the graphs it keeps (runner.h).
// --ops: each op of each step to FILE, as it was charged (model/pad.h, OpTrace), tab separated: its bytes (a
// product's weights read, another op's touched) and of them those not in the cache, host CPU, wall clock and
// overhead, the device's compute and its time charged,
// and with --meter the bytes the counter in that file (resctrl's mbm_total_bytes of the process's group) went
// up by over the op.
// One line a step on stdout (tab separated, a header first): its times and padding, a hash of what it
// gave, the graphs kept after it (how many, their bytes), the graphs built and run again so far, the
// process's heap in use (malloc's: its arena and its mapped blocks), and the reads from the device's storage
// (the table rows: reads, bytes, the device's time for them, the CPU they took on the host, not padded), and
// of the ops' memory time what is beyond their compute (the device waiting on its memory).
// While a node sleeps, its CPU must not idle, or the core clocks down and its CPU work after a
// sleep is measured slow: run a burner at the lowest priority on it, in a cgroup with cpu.idle 1
// beside the nodes' (emulator/cgroup.py, burners_on).
#include <fcntl.h>
#include <malloc.h>
#include <unistd.h>
#include <sys/resource.h>
#include <time.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "base/clock.h"
#include "base/util.h"
#include "ggml-cpu.h"
#include "model/gguf_model.h"
#include "model/model.h"
#include "model/runner.h"

namespace {

struct Wait : Exchange {
	uint64_t ar_ns = 0;
	bool sum(int, int, std::vector<float> &) override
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
	std::string ops_path, meter_path;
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
		else
			die("unknown option %s", a.c_str());
	}
	if (model.empty())
		die("--model is needed");
	dev.cache = (size_t)(cache_kib * 1024);
	if (dev.padded() && !(dev.cache > 0 && dev.gbs > 0))
		die("--pad needs the device's bandwidth and --cache-kib (each above 0)");

	GgufModel g;
	g.open(model);
	Hparams hp;
	hp.load(g);
	const int64_t n_vocab = g.get("output.weight").meta->ne[1];
	const Slice slice = shard_slice(G, P, shard / P, shard % P, hp.n_layer, n_vocab);

	const uint64_t l0 = mono_ns();
	Model m;
	m.load(model, slice, true);
	malloc_trim(0);
	ggml_backend_t be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, 1);
	State st;
	st.init(m, be, n_prompt + n_steps + 1);
	Runner r(m, be);
	r.pad.dev = dev;
	r.pad.settle_spin = settle_spin;
	if (dev.padded()) {
		const uint64_t c0 = mono_ns();
		r.pad.calibrate(be, 8);
		fprintf(stderr, "products calibrated in %.2f s: %s\n", (mono_ns() - c0) / 1e9, r.pad.costs.str().c_str());
	}
	if (graph_cap_mib >= 0)
		r.graph_cap = (size_t)(graph_cap_mib * 1048576);
	Wait ex;
	ex.ar_ns = ar_ns;
	FILE *ops = nullptr;
	std::vector<OpTrace> trace;
	if (!ops_path.empty()) {
		ops = fopen(ops_path.c_str(), "w");
		if (!ops)
			die("cannot write %s", ops_path.c_str());
		fprintf(ops, "step\ti\top\tname\tproduct\tbytes\tcold\tcpu_ns\twall_ns\tover_ns\tcompute_ns\tdevice_ns\tmoved\n");
		r.pad.trace = &trace;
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
		shard, slice.first, slice.last, slice.rank, slice.P, (long long)slice.head_lo, (long long)slice.head_hi,
		m.w.bytes / 1073741824.0, m.table_bytes() / 1073741824.0, (mono_ns() - l0) / 1e9);

	// the same inputs every run: token ids, and the hidden state of a node before
	const int E = m.hl.n_embd, HC = m.hl.hc;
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
		const uint64_t now = mono_ns();
		if (start_at > now)
			sleep_ns(start_at - now);
		else
			fprintf(stderr, "started %.3f s late\n", (now - start_at) / 1e9);
	}
	printf("step\tT\twall_ns\tthread_cpu_ns\tprocess_cpu_ns\tcompute_ns\tbuild_ns\tgraphs\tmem_ns\tpad_ns\tmm_bytes\t"
	       "slept_ns\tlate_ns\tcold_ops\tcold_bytes\tpad_ops_ns\thash\tkept\tkept_bytes\tbuilt\tagain\tevicted\theap_bytes\t"
	       "storage_ops\tstorage_bytes\tstorage_ns\tstorage_cpu_ns\tbound_ns\n");
	StepOut out;
	int done = 0;
	auto len = [&](int at) { return at < n_prompt ? std::min(8, n_prompt - at) : 1; };	// a step's tokens
	for (int s = 0; done < n_prompt + n_steps; s++) {
		const int T = len(done);
		StepIn in;
		in.tokens = tokens.data() + done;
		in.hidden = m.has_embd ? nullptr : hidden.data();
		in.T = T;
		in.again = done + T < n_prompt + n_steps && len(done + T) == T;	// as a node is told (Job::again)
		const uint64_t w0 = mono_ns(), c0 = thread_cpu_ns(), p0 = process_cpu_ns();
		r.step(st, in, out, slice.P > 1 ? &ex : nullptr);
		const uint64_t wall = mono_ns() - w0, cpu = thread_cpu_ns() - c0, pcpu = process_cpu_ns() - p0;
		const PadCounts &n = r.pad.n;
		const GraphStats gs = r.graph_stats();
		const struct mallinfo2 mi = mallinfo2();
		printf("%d\t%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%016llx\t%zu\t%zu\t%llu\t%llu\t"
		       "%llu\t%zu\t%llu\t%llu\t%llu\t%llu\t%llu\n", s, T,
		       (unsigned long long)wall, (unsigned long long)cpu, (unsigned long long)pcpu,
		       (unsigned long long)out.times.compute, (unsigned long long)out.times.build, out.times.graphs,
		       (unsigned long long)n.mem_ns, (unsigned long long)n.pad_ns, (unsigned long long)n.mm_bytes,
		       (unsigned long long)n.slept_ns, (unsigned long long)n.late_ns, (unsigned long long)n.cold_ops,
		       (unsigned long long)n.cold_bytes, (unsigned long long)n.pad_ops_ns, (unsigned long long)fnv(out.logits.empty() ? out.hidden : out.logits),
		       gs.kept, gs.bytes, (unsigned long long)gs.built, (unsigned long long)gs.again, (unsigned long long)gs.evicted,
		       mi.uordblks + mi.hblkhd, (unsigned long long)n.storage_ops, (unsigned long long)n.storage_bytes,
		       (unsigned long long)n.storage_ns, (unsigned long long)n.storage_cpu_ns, (unsigned long long)n.bound_ns);
		fflush(stdout);
		for (size_t i = 0; ops && i < trace.size(); i++) {
			const OpTrace &o = trace[i];
			fprintf(ops, "%d\t%zu\t%s\t%s\t%d\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\t%llu\n", s, i,
				ggml_op_name((ggml_op)o.op), o.name.c_str(), o.product, (unsigned long long)o.bytes,
				(unsigned long long)o.cold, (unsigned long long)o.cpu, (unsigned long long)o.wall, (unsigned long long)o.over,
				(unsigned long long)o.compute, (unsigned long long)o.device, (unsigned long long)o.moved);
		}
		trace.clear();
		done += T;
	}
	return 0;
}
