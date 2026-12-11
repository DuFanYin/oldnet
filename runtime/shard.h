// A node's shard (compute.h): read on a thread of its own, held under the node's CPU.
//
// Every shard is read from the plan's one model file; storage_mbs makes a read from storage take as long
// as it would. A shard the storage does not hold is first fetched over the network from the node the
// protocol names (fetch.h): as many bytes as the shard's, as fast as the links and the source let them
// go; a fetch that fails is a read that fails. A load begins once the requests' threads are done; the
// old shard goes first. A newer load leaves an older one where it is (its fetch and its storage time
// stop; the protocol drops what is not of its load epoch).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>

#include "model/runner.h"
#include "runtime/plan.h"

// The node's CPU, one holder at a time. Who asks for it gives a claim (claim()): the work of fewer tokens
// first (a decode step before a prompt's chunk, whose stretches between all-reduces are as many times as
// long), then the lower request number, then who asked first. Every node of a stage holds the same
// requests' steps and orders them alike, so its nodes compute the same request's stretch at once and
// its all-reduces are not kept waiting by a node busy with another request. The holder lets the CPU go
// at an all-reduce, at its end, and mid-graph between two ops when a claim before its own waits
// (outranked, yield; model/runner.h's Turn). Nothing waits behind a later claim for long but what a full
// CPU makes wait: a request has a node's CPU for one stage's stretch of each step.
struct Turns {
	static uint64_t claim(int tokens, uint32_t req) { return (uint64_t)(uint32_t)tokens << 32 | req; }
	void lock(uint64_t claim = 0);	// 0: before every step (a shard's load)
	void unlock();
	bool outranked() const		// a claim before the holder's waits (cheap: asked between ops)
	{
		return first.load(std::memory_order_relaxed) < holder.load(std::memory_order_relaxed);
	}
	void yield();			// the CPU to it, and taken again with the holder's claim

private:
	std::mutex mu;
	std::condition_variable cv;
	std::set<std::pair<uint64_t, uint64_t>> waiting;	// claim, when asked
	uint64_t next = 0;
	bool held = false;
	std::atomic<uint64_t> first{ UINT64_MAX };	// the first claim waiting
	std::atomic<uint64_t> holder{ 0 };		// the holder's claim
	void note_first() { first.store(waiting.empty() ? UINT64_MAX : waiting.begin()->first, std::memory_order_relaxed); }
};

struct ShardSlot {
	// called on the reading thread
	struct Hooks {
		std::function<void(const std::string &)> log;
		std::function<void(uint32_t epoch, bool ok)> loaded;	// the load of epoch done, or failed
		std::function<void(int shard)> fetched;			// now in this node's storage
	};
	ShardSlot(const Plan &p, ggml_backend_t be, Turns &cpu, Hooks hooks);
	~ShardSlot();		// a load under way stops where it can and is waited for

	// what shard is, of the plan's layout
	Slice slice_of(int shard) const;
	// Read shard for the load of epoch, from node from's storage first if this one's does not hold it
	// (stored false; from < 0: from nowhere, it fails), once ready() (asked now and then). The loop's
	// thread; a newer load replaces it.
	void load(int shard, int from, uint32_t epoch, bool stored, std::function<bool()> ready);

	// held with the CPU: the model and its Runner (none while a load is under way or after one failed),
	// what they hold and the load epoch they are of
	std::unique_ptr<Model> model;
	std::unique_ptr<Runner> runner;
	Slice slice;
	uint32_t epoch = 0;

private:
	struct Ask {
		int shard = -1, from = -1;
		uint32_t epoch = 0;
		bool stored = false;
		std::function<bool()> ready;
		uint64_t no = 0;
	};
	const Plan &plan;
	ggml_backend_t be;
	Turns &cpu;
	Hooks hooks;
	int n_layer = 0;
	int64_t n_vocab = 0;
	std::mutex mu;			// asked, stopping
	std::condition_variable cv;
	Ask asked;			// the newest load asked, not taken yet (no 0: none)
	bool stopping = false;
	std::atomic<uint64_t> newest{ 0 };	// the newest load's number: an older one stops
	std::thread th;

	void run();
	void read(const Ask &a);
	bool fetch(const Ask &a, double bytes, double tables);
	void failed(uint32_t epoch_);
	bool wait_ns(uint64_t ns, uint64_t no);		// false: a newer load, or stopping, meanwhile
	bool stale(uint64_t no) const { return no != newest; }
	void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));
};
