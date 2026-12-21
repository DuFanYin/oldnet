// A device that several threads of the host's process use (the runtime's node: its loop's thread charges its core the
// protocol's work, its compute's thread asks when its own work ends, and the protocol and the compute ask its storage):
// its one core (core.h), charged under one lock, and its storage (storage.h), whose queue a thread of its own runs.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

#include "device/clock.h"
#include "device/core.h"
#include "device/spec.h"
#include "device/storage.h"

namespace device {

class SharedDevice {
public:
	SharedDevice(const CoreCosts &c, const StorageSpec &s) : costs(c), storage(s) {}
	const CoreCosts costs;
	const StorageSpec storage;

	// its core, as CoreTimeline's
	uint64_t high(uint64_t t, uint64_t w)
	{
		std::lock_guard<std::mutex> l(mu);
		return core_.high(t, w);
	}
	uint64_t free_at() const
	{
		std::lock_guard<std::mutex> l(mu);
		return core_.free_at();
	}
	uint64_t low_end(uint64_t t, uint64_t w) const
	{
		std::lock_guard<std::mutex> l(mu);
		return core_.low_end(t, w);
	}
	void low_from(uint64_t t)
	{
		std::lock_guard<std::mutex> l(mu);
		core_.low_from(t);
	}
	void low_none()
	{
		std::lock_guard<std::mutex> l(mu);
		core_.low_none();
	}

	// Its storage: a request of `tier` that may start at `from`, run by the storage's thread in its turn, a piece at a
	// time on the device's clock, each from when the storage is free and the request may start. start, when it first
	// has the storage, on that thread: what the host does for it (its files read or written, within its first piece's
	// time) and the device's ns it takes; done, once its last piece has ended, on that thread, with when. owner: whose it
	// is (storage_forget). Not emulated, it takes no time
	uint64_t storage_ask(StorageTier tier, uint64_t from, std::function<uint64_t()> start, std::function<void(uint64_t)> done,
			     const void *owner = nullptr)
	{
		std::lock_guard<std::mutex> l(smu_);
		if (!worker_.joinable())
			worker_ = std::thread([this] { storage_run(); });
		const uint64_t id = queue_.push(tier, from);
		calls_[id] = Calls{ std::move(start), std::move(done), owner, tier };
		scv_.notify_all();
		return id;
	}
	void storage_raise(uint64_t id, StorageTier tier)
	{
		std::lock_guard<std::mutex> l(smu_);
		queue_.raise(id, tier);
		if (auto it = calls_.find(id); it != calls_.end())
			it->second.tier = std::min(it->second.tier, tier);
		scv_.notify_all();
	}
	void storage_cancel(uint64_t id)	// nothing more of it (a piece under way ends); its done is not called
	{
		std::lock_guard<std::mutex> l(smu_);
		queue_.cancel(id);
		calls_.erase(id);
		scv_.notify_all();
	}
	// what a thread waits for later: done, and when it ended
	struct StorageEnd {
		std::atomic<bool> done{ false };
		std::atomic<uint64_t> end{ 0 };
	};
	// ... a request of ns that the asking thread waits for later (storage_end)
	std::shared_ptr<StorageEnd> storage_ahead(StorageTier tier, uint64_t from, uint64_t ns)
	{
		auto e = std::make_shared<StorageEnd>();
		storage_ask(tier, from, [ns] { return ns; }, [this, e](uint64_t end) {
			std::lock_guard<std::mutex> l(smu_);
			e->end = end;
			e->done = true;
			scv_.notify_all();
		});
		return e;
	}
	// when it ended, once it has
	uint64_t storage_end(const StorageEnd &e)
	{
		std::unique_lock<std::mutex> l(smu_);
		scv_.wait(l, [&] { return e.done.load() || stop_; });
		return e.end;
	}
	// ... one this thread waits for now: when it ended; 0 if going_on said no meanwhile (asked now and then), and it went
	uint64_t storage_wait(StorageTier tier, uint64_t from, uint64_t ns, const std::function<bool()> &going_on = {})
	{
		auto e = std::make_shared<StorageEnd>();
		const uint64_t id = storage_ask(tier, from, [ns] { return ns; }, [this, e](uint64_t end) {
			std::lock_guard<std::mutex> l(smu_);
			e->end = end;
			e->done = true;
			scv_.notify_all();
		});
		std::unique_lock<std::mutex> l(smu_);
		while (!e->done && !stop_) {
			if (going_on && !going_on()) {
				queue_.cancel(id);
				calls_.erase(id);
				return 0;
			}
			scv_.wait_for(l, std::chrono::milliseconds(10));
		}
		return e->end;
	}
	// owner's requests: its reads go, under way too, its writes are done first; once none is left, nor under way
	void storage_forget(const void *owner)
	{
		std::unique_lock<std::mutex> l(smu_);
		for (auto it = calls_.begin(); it != calls_.end();)
			if (it->second.owner == owner && it->second.tier != StorageTier::write) {
				queue_.cancel(it->first);
				it = calls_.erase(it);
			} else
				++it;
		scv_.wait(l, [&] {
			return stop_ || (running_owner_ != owner &&
					 std::none_of(calls_.begin(), calls_.end(), [&](const auto &c) { return c.second.owner == owner; }));
		});
	}
	// its storage's pieces so far, and the ns the requests waited for others'
	StorageQueue::Counts storage_counts() const
	{
		std::lock_guard<std::mutex> l(smu_);
		return queue_.counts();
	}
	~SharedDevice()
	{
		{
			std::lock_guard<std::mutex> l(smu_);
			stop_ = true;
		}
		scv_.notify_all();
		if (worker_.joinable())
			worker_.join();
	}

private:
	mutable std::mutex mu;
	CoreTimeline core_;

	struct Calls {
		std::function<uint64_t()> start;
		std::function<void(uint64_t)> done;
		const void *owner = nullptr;
		StorageTier tier = StorageTier::write;
	};
	mutable std::mutex smu_;
	std::condition_variable scv_;
	StorageQueue queue_{ storage_piece_ns(storage) };
	std::map<uint64_t, Calls> calls_;
	uint64_t free_ = 0;		// the storage busy until then
	uint64_t running_ = 0;		// the request whose start or piece runs now (0: none), and whose
	const void *running_owner_ = nullptr;
	bool stop_ = false;
	std::thread worker_;		// made with the first request

	// the storage's thread: the queue, a piece at a time
	void storage_run()
	{
		std::unique_lock<std::mutex> l(smu_);
		while (!stop_) {
			const uint64_t now = device_ns();
			const std::optional<StorageQueue::Next> n = queue_.next(now, free_);
			if (!n) {
				scv_.wait(l);
				continue;
			}
			if (n->at > now) {
				scv_.wait_for(l, std::chrono::nanoseconds(host_span(n->at - now)));
				continue;
			}
			Calls &c = calls_[n->id];
			running_ = n->id;
			running_owner_ = c.owner;
			if (!n->begun) {
				std::function<uint64_t()> start = std::move(c.start);
				l.unlock();
				const uint64_t ns = start ? start() : 0;
				l.lock();
				queue_.begin(n->id, storage.on() ? ns : 0);
			}
			if (!queue_.pending(n->id)) {	// cancelled meanwhile
				running_ = 0;
				running_owner_ = nullptr;
				scv_.notify_all();
				continue;
			}
			const StorageQueue::Piece p = queue_.piece(n->id, n->at);
			free_ = p.end;
			// the storage busy till then; its asker waits for it unless it went meanwhile (storage_cancel)
			while (!stop_ && device_ns() < p.end && calls_.count(n->id))
				scv_.wait_for(l, std::chrono::nanoseconds(host_span(p.end - device_ns())));
			if (p.last) {
				std::function<void(uint64_t)> done;
				if (auto it = calls_.find(n->id); it != calls_.end()) {
					done = std::move(it->second.done);
					calls_.erase(it);
				}
				if (done) {
					l.unlock();
					done(p.end);
					l.lock();
				}
			}
			running_ = 0;
			running_owner_ = nullptr;
			scv_.notify_all();
		}
	}
};

}	// namespace device
