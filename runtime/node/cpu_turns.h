// The node's CPU, one holder at a time.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <set>
#include <utility>

namespace runtime {

// Who asks for the CPU gives a claim (protocol/io/compute.h, cpu_turn_order). The lowest claim has it next, and of
// equal ones who asked first. The holder yields it at an all-reduce, at its end, and between two ops of a graph when a
// claim before its own waits (model/run/runner.h, CpuTurn).
class CpuTurns {
public:
	void lock(uint64_t claim = 0);  // 0: before every step (a shard's load)
	void unlock();
	// A claim before the holder's waits. Cheap: asked between ops.
	bool is_outranked() const
	{
		return first_waiting_.load(std::memory_order_relaxed) < holder_.load(std::memory_order_relaxed);
	}
	void yield();  // the CPU to that one, and taken again for the holder's claim

private:
	void take_turn(uint64_t claim, std::unique_lock<std::mutex> &lock);  // waits among the others
	void update_first_waiting();

	std::mutex mutex_;
	std::condition_variable changed_;
	std::set<std::pair<uint64_t, uint64_t>> waiting_;  // claim, when asked
	uint64_t asked_count_ = 0;
	bool is_held_ = false;
	std::atomic<uint64_t> first_waiting_{ UINT64_MAX };  // the first claim waiting
	std::atomic<uint64_t> holder_{ 0 };                  // the holder's claim
};

// The CPU held for a claim to the end of the scope, but where it is yielded in between.
class CpuHold {
public:
	explicit CpuHold(CpuTurns &turns, uint64_t claim = 0)
		: turns_(turns),
		  claim_(claim)
	{
		take();
	}
	~CpuHold()
	{
		if (is_held_)
			release();
	}
	CpuHold(const CpuHold &) = delete;
	CpuHold &operator=(const CpuHold &) = delete;

	void release();
	uint64_t take();  // again. Returns the ns that it waited

private:
	CpuTurns &turns_;
	const uint64_t claim_;
	bool is_held_ = false;
};

}  // namespace runtime
