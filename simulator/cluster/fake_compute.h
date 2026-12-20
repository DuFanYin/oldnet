// A node's compute side (fake_compute.cpp says how it computes): one CPU, a step of each request at a time, the
// requests in turn. It does what the protocol's ComputeSide asks (protocol/io.h), on the
// node's machine (machine.h) and its storage (fake_storage.h), and answers the protocol through the machine.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "simulator/cluster/fake_network.h"
#include "simulator/cluster/fake_storage.h"
#include "simulator/cluster/machine.h"
#include "simulator/cluster/simulation_environment.h"

namespace simulator {

// what a compute side holds: the oracle reads it (as facts), the compute side alone writes it
struct FakeComputeData {
	struct FakeKvCache {
		int32_t n_past = 0;
		uint64_t hash = 0;
	};
	struct FakeStep {			// a step being computed, or the head's rows of a request (head)
		protocol::StepJob job;
		bool head = false;	// the head's rows of the last stage's input (ComputeSide::head): job.hidden, job.T = 1
		uint64_t no = 0;
		int allreduces_done = 0;	// the stage's own all-reduces passed
		uint32_t allreduce = 0;	// the one it waits at (head_allreduce: the head's; handoff_allreduce: the stage before's)
		size_t own = 0;		// the own bytes of its partial sum at the all-reduce it waits at
		uint64_t acc = 0;	// the step so far
		bool ready = false;	// wants the CPU
		bool waiting = false;	// at an all-reduce
		bool begun = false;
		bool cut = false;	// its stretch cut short by a step to go first: left ns of it to compute
		uint64_t left = 0;
		int32_t token = protocol::no_token;
	};
	int shard = -1;
	uint32_t load_epoch = 0;
	std::map<uint32_t, FakeKvCache> kv_caches;
	std::map<uint32_t, FakeStep> steps;
	std::map<uint32_t, FakeStep> heads;		// the head's rows being computed, by request (they take the CPU as steps do)
	bool busy = false, loading = false;
	bool ok = false;			// its shard loaded: it computes on its shard (the oracle's fact)
	uint64_t stretch = 0, load_no = 0;	// stale timers do nothing
	uint32_t running = 0;			// busy: the request whose stretch is computed, and its step
	uint64_t running_no = 0;
	// ... the piece of it computed now: from when, how much (ns of the core to itself), and when it ends, the high work
	// charged to the machine's core so far having had the core first (Machine::core; looked at again then)
	uint64_t piece_start = 0, piece_dt = 0, piece_end = 0;
};

class FakeCompute : public FakeComputeData, public protocol::ComputeSide {
public:
	// peer: another node's compute side (the cluster's), whose machine and storage a shard is fetched from
	using Peer = std::function<const FakeCompute &(int node)>;
	FakeCompute(SimulationEnvironment &w, Machine &m, FakeStorage &store, FakeNetwork &net, const EndpointProcesses &hosts, Peer peer)
		: w(w), m(m), store(store), net(net), hosts(hosts), peer(std::move(peer))
	{
	}
	// what the protocol asks (protocol/io.h, ComputeSide). load: from >= 0, the node whose storage the shard is fetched
	// from
	void compute(protocol::StepJob &&j) override;
	void head(uint32_t request_id, int32_t step, std::vector<char> &&input) override;
	void allreduce_in(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, protocol::AllreduceInput &&in) override;
	void forget(uint32_t request_id) override;
	void snapshot(uint32_t request_id, uint32_t kv_cache_version) override;
	void restore(uint32_t request_id, uint32_t kv_cache_version, int32_t n_past, std::vector<char> &&blob) override;
	void load(int shard, int from, uint32_t load_epoch) override;
	const std::vector<protocol::AllreduceBytes> &allreduce_bytes(int g) const override { return w.allreduce_bytes.at((size_t)g); }
	protocol::AllreduceBytes handoff_bytes(int g) const override { return w.handoff_bytes(g); }
	// the cluster's two writes: the process goes or starts (what it held is gone), the corrupt fault (its KV caches
	// changed: the checks must say so)
	void reset() { static_cast<FakeComputeData &>(*this) = FakeComputeData{}; }
	void corrupt();

private:
	SimulationEnvironment &w;
	Machine &m;
	FakeStorage &store;
	FakeNetwork &net;
	const EndpointProcesses &hosts;
	const Peer peer;

	// allreduce_in's three cases (AllreduceInput::Kind)
	void add(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials);
	void sum_in(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum);
	void add_slice(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce, uint32_t slice,
		       std::vector<std::vector<char>> &&slices);
	// the step of request_id waiting at this all-reduce, of that KV cache and step (nullptr: none)
	FakeStep *waiting_at(uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce);
	void begin(FakeStep &r);	// the step's start: its KV cache's place checked, what it computes from
	void schedule();
	void stretch_done(uint32_t request_id, uint64_t step_no, uint64_t stretch_no);	// a stretch of a step computed
	void head_done(uint32_t request_id);
	void finish(uint32_t request_id);
	void late_callback(const FakeStep &r);	// PlantedBugs::forgotten_answer
	// a step's rows of T tokens to this node on stage g, from the first node in its order (rows_order) that holds the
	// tables g reads, runs and talks with it both ways: a question and its answer a table (both: the simulation's
	// stage 0 reads both), over the links with nothing else on them, and its storage reading them between in its turn
	// (Layout::holds_tables, runtime/node/rows.h); none such: nothing
	std::optional<uint64_t> rows_ns(int g, int T);
	// the storage reading a step's rows of T tokens of both tables, a read a row (the runtime's RowReader, RowServer)
	uint64_t rows_read_ns(int T) const;
	std::vector<char> kv_cache_blob(int shard, const FakeKvCache &st) const;
	// A fetch's bytes through both storages (load): read from the source's and written to this one's, a piece at a
	// time, each once the one before would be across the link alone and read; the fetch is done once the network has
	// brought them all and the last is written
	struct FetchPieces {
		Machine *src = nullptr;			// the source's machine
		std::function<bool()> wanted;		// the fetch still is (FakeNetwork::bulk's)
		uint64_t left = 0;			// bytes not read yet
		uint64_t written = 0;			// when the last piece asked is written
		bool net = false, over = false;		// the network has brought them all; the last piece is asked
		std::function<void()> done;		// once both are
	};
	void fetch_piece(const std::shared_ptr<FetchPieces> &f);
};

}	// namespace simulator
