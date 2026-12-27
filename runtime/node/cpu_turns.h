// The node's CPU, one holder at a time. Who asks for it gives a claim (protocol/io/compute.h, cpu_turn_order): the work
// of fewer tokens first (the head's rows of a step, made for another, before a prompt's chunk, whose stretches between
// all-reduces are as many times as long), then who asked first. The holder lets the CPU go
// at an all-reduce, at its end, and mid-graph between two ops when a claim before its own waits
// (outranked, yield; model/run/runner.h's CpuTurn).
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <set>
#include <utility>

#include "protocol/io/compute.h"

namespace runtime {

struct CpuTurns {
	void lock(uint64_t claim = 0);  // 0: before every step (a shard's load)
	void unlock();
	bool outranked() const  // a claim before the holder's waits (cheap: asked between ops)
	{
		return first.load(std::memory_order_relaxed) < holder.load(std::memory_order_relaxed);
	}
	void yield();  // the CPU to it, and taken again with the holder's claim

private:
	std::mutex mu;
	std::condition_variable cv;
	std::set<std::pair<uint64_t, uint64_t>> waiting;  // claim, when asked
	uint64_t next = 0;
	bool held = false;
	std::atomic<uint64_t> first{ UINT64_MAX };  // the first claim waiting
	std::atomic<uint64_t> holder{ 0 };          // the holder's claim
	void note_first()
	{
		first.store(waiting.empty() ? UINT64_MAX : waiting.begin()->first, std::memory_order_relaxed);
	}
};

}  // namespace runtime
