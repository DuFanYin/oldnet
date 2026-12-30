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

// What a job did on the host: how many reads or writes, of how many bytes, and how much of its time has gone by.
struct StorageWork {
	uint64_t accesses = 0, bytes = 0, spent_ns = 0;
};

enum class StorageAccess : uint8_t { read, write };

// One thread that does the jobs one at a time, a turn at a time, the highest priority first (protocol/io/storage.h). A
// job lasts as long as the storage that the spec says takes for it. If the spec says none, it lasts as long as the host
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

	// Asks for a job that may start at `ready_at`. Returns its number. step: protocol::storage_step.
	// - start runs when the job first has the storage. It does the host's work and says what that was.
	// - done runs once the job's last turn has ended, and is told when that was.
	// Both run on the storage's thread.
	uint64_t add_job(StorageAccess access, protocol::Priority priority, uint64_t ready_at,
		std::function<StorageWork()> start, std::function<void(uint64_t ended_at)> done, int32_t step = 0);
	// Takes a job back: nothing more of it is done, and its done is not called. A turn of it that is under way
	// still takes its whole time.
	void cancel(uint64_t job);
	// Takes every read back, and returns once every write is done. The process is ending: nobody waits for a read
	// any more.
	void finish_writes();

	// Waits on this thread for a read whose work the host has done already. Returns when the job ended, or
	// nothing if still_wanted, asked now and then, said no meanwhile. If the spec says no storage, it returns at
	// once.
	std::optional<uint64_t> wait(protocol::Priority priority, uint64_t ready_at, const StorageWork &work,
		const std::function<bool()> &still_wanted = {});

	bool has_duration() const { return spec_.has_duration(); }
	device::StorageQueue::Counts counts() const;

private:
	struct Job {
		std::function<StorageWork()> start;
		std::function<void(uint64_t)> done;
		StorageAccess access = StorageAccess::write;
	};
	void run();
	void do_turn(const device::StorageQueue::NextTurn &next, std::unique_lock<std::mutex> &lock);
	uint64_t time_left(const StorageWork &work) const;

	const device::StorageSpec spec_;
	mutable std::mutex mutex_;
	std::condition_variable changed_;
	device::StorageQueue queue_{ device::max_storage_turn_ns(spec_) };
	std::map<uint64_t, Job> jobs_;  // by number: those in the queue
	uint64_t free_at_ = 0;          // the storage is busy until then
	bool is_working_ = false;       // a turn is under way, its start or done included
	bool stopping_ = false;
	std::thread thread_;  // made with the first job
};

}  // namespace runtime
