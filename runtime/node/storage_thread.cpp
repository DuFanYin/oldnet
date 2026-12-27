#include "runtime/node/storage_thread.h"

#include <algorithm>
#include <chrono>
#include <future>
#include <memory>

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

uint64_t StorageThread::ask(protocol::StorageTier tier, uint64_t from, std::function<StorageWork()> start,
	std::function<void(uint64_t)> done, const void *owner)
{
	const std::lock_guard<std::mutex> lock(mutex_);
	if (!thread_.joinable())
		thread_ = std::thread([this] { run(); });
	const uint64_t request = queue_.push((int)tier, protocol::takes_turns(tier), from);
	requests_[request] = Request{ std::move(start), std::move(done), owner, tier };
	changed_.notify_all();
	return request;
}

void StorageThread::cancel(uint64_t request)
{
	const std::lock_guard<std::mutex> lock(mutex_);
	queue_.cancel(request);
	requests_.erase(request);
	changed_.notify_all();
}

void StorageThread::finish_writes(const void *owner)
{
	std::unique_lock<std::mutex> lock(mutex_);
	std::erase_if(requests_, [&](const auto &entry) {
		const bool goes = entry.second.owner == owner && !protocol::is_write(entry.second.tier);
		if (goes)
			queue_.cancel(entry.first);
		return goes;
	});
	changed_.notify_all();
	changed_.wait(lock, [&] {
		return stopping_ ||
			(running_owner_ != owner &&
				std::none_of(requests_.begin(), requests_.end(),
					[&](const auto &entry) { return entry.second.owner == owner; }));
	});
}

std::optional<uint64_t> StorageThread::wait(
	protocol::StorageTier tier, uint64_t from, const StorageWork &work, const std::function<bool()> &still_wanted)
{
	if (!takes_time())
		return from;
	const auto promise = std::make_shared<std::promise<uint64_t>>();
	std::future<uint64_t> ended_at = promise->get_future();
	const uint64_t request =
		ask(tier, from, [work] { return work; }, [promise](uint64_t t) { promise->set_value(t); });
	while (ended_at.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
		if (still_wanted && !still_wanted()) {
			cancel(request);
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
	const uint64_t all = spec_.ns(work.accesses, work.bytes);
	return all > work.spent_ns ? all - work.spent_ns : 0;
}

void StorageThread::run()
{
	std::unique_lock<std::mutex> lock(mutex_);
	while (!stopping_) {
		const uint64_t now = device_ns();
		const std::optional<StorageQueue::Next> next = queue_.next(now, free_from_);
		if (!next)
			changed_.wait(lock);
		else if (next->at > now)
			changed_.wait_for(lock, std::chrono::nanoseconds(host_span(next->at - now)));
		else
			do_piece(*next, lock);
	}
}

void StorageThread::do_piece(const StorageQueue::Next &next, std::unique_lock<std::mutex> &lock)
{
	running_owner_ = requests_.at(next.id).owner;
	if (!next.begun) {
		const std::function<StorageWork()> start = std::move(requests_.at(next.id).start);
		lock.unlock();
		const StorageWork work = start();
		lock.lock();
		queue_.begin(next.id, time_left(work));
	}
	if (queue_.pending(next.id)) {  // (it may have been cancelled meanwhile)
		const StorageQueue::Piece piece = queue_.piece(next.id, next.at);
		free_from_ = piece.end;
		// The piece lasts until then. Nobody waits for it once its request is cancelled.
		while (!stopping_ && device_ns() < piece.end && requests_.count(next.id))
			changed_.wait_for(lock, std::chrono::nanoseconds(host_span(piece.end - device_ns())));
		if (const auto request = requests_.find(next.id); piece.last && request != requests_.end()) {
			const std::function<void(uint64_t)> done = std::move(request->second.done);
			requests_.erase(request);
			lock.unlock();
			done(piece.end);
			lock.lock();
		}
	}
	running_owner_ = nullptr;
	changed_.notify_all();
}

}  // namespace runtime
