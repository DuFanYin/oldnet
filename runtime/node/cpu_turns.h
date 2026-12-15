// The node's CPU, one holder at a time. Who asks for it gives a claim (claim()): the work of fewer tokens
// first (a decode step before a prompt's chunk, whose stretches between all-reduces are as many times as
// long), then the lower request number, then who asked first. Every node of a stage holds the same
// requests' steps and orders them alike, so its nodes compute the same request's stretch at once and
// its all-reduces are not kept waiting by a node busy with another request. The holder lets the CPU go
// at an all-reduce, at its end, and mid-graph between two ops when a claim before its own waits
// (outranked, yield; model/run/runner.h's CpuTurn). Nothing waits behind a later claim for long but what a full
// CPU makes wait: a request has a node's CPU for one stage's stretch of each step.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <set>
#include <utility>

#include "protocol/io.h"

namespace runtime {

struct CpuTurns {
	static uint64_t claim(int tokens, uint32_t req) { return protocol::step_claim(tokens, req); }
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

}	// namespace runtime
