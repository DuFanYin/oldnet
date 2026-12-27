// The node's storage as its process uses it: one thread does what is asked of it, in the order of device/storage.h.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <thread>

#include "device/spec.h"
#include "device/storage.h"
#include "protocol/io/storage.h"

namespace runtime {

// What a request did on the host: how many reads or writes, of how many bytes, and how much of its time has gone by.
struct StorageWork {
	uint64_t accesses = 0, bytes = 0, spent_ns = 0;
};

// One thread that does the requests one at a time, a piece at a time, the first tier first (StorageTier). A request
// lasts as long as the storage that the spec says takes for it. If the spec says none, it lasts as long as the host
// takes.
class StorageThread {
public:
	explicit StorageThread(const device::StorageSpec &spec = {})
		: spec_(spec)
	{
	}
	~StorageThread();
	StorageThread(const StorageThread &) = delete;
	StorageThread &operator=(const StorageThread &) = delete;

	// Asks for a request that may start at `from`. Returns its number.
	// - start runs when the request first has the storage. It does the host's work and says what that was.
	// - done runs once the request's last piece has ended, and is told when that was.
	// Both run on the storage's thread. owner: whose request it is (finish_writes).
	uint64_t ask(protocol::StorageTier tier, uint64_t from, std::function<StorageWork()> start,
		std::function<void(uint64_t ended_at)> done, const void *owner = nullptr);
	// Takes a request back: nothing more of it is done, and its done is not called. A piece of it that is under way
	// ends.
	void cancel(uint64_t request);
	// Takes the owner's reads back and returns once its writes are done.
	void finish_writes(const void *owner);

	// Waits on this thread for a request whose work the host has done already. Returns when the request ended, or
	// nothing if still_wanted, asked now and then, said no meanwhile. If the spec says no storage, it returns at
	// once.
	std::optional<uint64_t> wait(protocol::StorageTier tier, uint64_t from, const StorageWork &work,
		const std::function<bool()> &still_wanted = {});

	bool takes_time() const { return spec_.on(); }
	device::StorageQueue::Counts counts() const;

private:
	struct Request {
		std::function<StorageWork()> start;
		std::function<void(uint64_t)> done;
		const void *owner = nullptr;
		protocol::StorageTier tier = protocol::StorageTier::write;
	};
	void run();
	void do_piece(const device::StorageQueue::Next &next, std::unique_lock<std::mutex> &lock);
	uint64_t time_left(const StorageWork &work) const;

	const device::StorageSpec spec_;
	mutable std::mutex mutex_;
	std::condition_variable changed_;
	device::StorageQueue queue_{ device::storage_piece_ns(spec_) };
	std::map<uint64_t, Request> requests_;  // by number: those in the queue
	uint64_t free_from_ = 0;                // the storage is busy until then
	const void *running_owner_ = nullptr;   // whose request has the storage now
	bool stopping_ = false;
	std::thread thread_;  // made with the first request
};

}  // namespace runtime
