#include "runtime/node/storage_thread.h"

#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <utility>

#include "device/clock.h"

using namespace device;

namespace runtime {

StorageThread::~StorageThread()
{
	{
		const std::lock_guard<std::mutex> lock(mutex_);
		stopping_ = true;
	}
	changed_.notify_all();
	if (thread_.joinable())
		thread_.join();
}

uint64_t StorageThread::add_job(StorageAccess access, protocol::Priority priority, uint64_t ready_at,
	std::function<StorageWork()> start, std::function<void(uint64_t)> done, int32_t step)
{
	const std::lock_guard<std::mutex> lock(mutex_);
	if (!thread_.joinable())
		thread_ = std::thread([this] { run(); });
	const uint64_t job = queue_.push(std::to_underlying(priority), protocol::takes_turns(priority), ready_at, step);
	jobs_[job] = Job{ std::move(start), std::move(done), access };
	changed_.notify_all();
	return job;
}

void StorageThread::cancel(uint64_t job)
{
	const std::lock_guard<std::mutex> lock(mutex_);
	queue_.cancel(job);
	jobs_.erase(job);
	changed_.notify_all();
}

void StorageThread::finish_writes()
{
	std::unique_lock<std::mutex> lock(mutex_);
	std::erase_if(jobs_, [&](const auto &entry) {
		const bool is_read = entry.second.access == StorageAccess::read;
		if (is_read)
			queue_.cancel(entry.first);
		return is_read;
	});
	changed_.notify_all();
	changed_.wait(lock, [&] { return stopping_ || (!is_working_ && jobs_.empty()); });
}

std::optional<uint64_t> StorageThread::wait(protocol::Priority priority, uint64_t ready_at, const StorageWork &work,
	const std::function<bool()> &still_wanted)
{
	if (!has_duration())
		return ready_at;
	const auto promise = std::make_shared<std::promise<uint64_t>>();
	std::future<uint64_t> ended_at = promise->get_future();
	const uint64_t job = add_job(StorageAccess::read, priority, ready_at, [work] { return work; },
		[promise](uint64_t t) { promise->set_value(t); });
	while (ended_at.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
		if (still_wanted && !still_wanted()) {
			cancel(job);
			return std::nullopt;
		}
		ended_at.wait_for(std::chrono::milliseconds(10));
	}
	return ended_at.get();
}

StorageQueue::Counts StorageThread::counts() const
{
	const std::lock_guard<std::mutex> lock(mutex_);
	return queue_.counts();
}

uint64_t StorageThread::time_left(const StorageWork &work) const
{
	const uint64_t all = spec_.duration_ns(work.accesses, work.bytes);
	return all > work.spent_ns ? all - work.spent_ns : 0;
}

void StorageThread::run()
{
	std::unique_lock<std::mutex> lock(mutex_);
	while (!stopping_) {
		const uint64_t now = device_ns();
		const std::optional<StorageQueue::NextTurn> next = queue_.find_next_turn(now, free_at_);
		if (!next)
			changed_.wait(lock);
		else if (next->starts_at > now)
			changed_.wait_for(lock, host_wait(next->starts_at - now));
		else
			do_turn(*next, lock);
	}
}

void StorageThread::do_turn(const StorageQueue::NextTurn &next, std::unique_lock<std::mutex> &lock)
{
	is_working_ = true;
	if (!next.has_begun) {
		const std::function<StorageWork()> start = std::move(jobs_.at(next.id).start);
		lock.unlock();
		const StorageWork work = start();
		lock.lock();
		queue_.begin(next.id, time_left(work));
	}
	if (queue_.is_pending(next.id)) {  // (it may have been cancelled meanwhile)
		const StorageQueue::Turn turn = queue_.take_turn(next.id, next.starts_at);
		free_at_ = turn.ends_at;
		// The turn lasts until then. Nobody waits for it once its job is cancelled.
		while (!stopping_ && device_ns() < turn.ends_at && jobs_.contains(next.id))
			changed_.wait_for(lock, host_wait(turn.ends_at - std::min(turn.ends_at, device_ns())));
		if (const auto job = jobs_.find(next.id); turn.is_last && job != jobs_.end()) {
			const std::function<void(uint64_t)> done = std::move(job->second.done);
			jobs_.erase(job);
			lock.unlock();
			done(turn.ends_at);
			lock.lock();
		}
	}
	is_working_ = false;
	changed_.notify_all();
}

}  // namespace runtime
