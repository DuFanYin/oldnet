// A node's storage, which outlives its process (a Duo's flash): <dir>/n<id>/ of the plan's run.
//   inc             the incarnation: 1 the first time the node starts, + 1 each start after
//   stores          the seats whose shares the storage holds (at first the layout's); the bytes
//                   themselves are all read from the plan's one model file
//   saves/<conv>_<seat>_<step>   the saves (M45); written whole or not at all (written to a .tmp
//                   file, synced, renamed into place; a .tmp left by a process killed while writing
//                   is deleted at the next start). Their write time is not emulated.
//
// The saves are written and deleted by a thread of their own, in the order they were put and
// dropped: the loop's thread does not wait on the storage to write. A save step writes a save on
// each node and those of the seats whose share it stores, and the kernel holds a writer to the rate
// the storage takes it: written on the loop's thread, the writes held it for seconds and its client
// took the node for gone (runs 1210-114221-e4-n120-c16, 1210-121758). A save not written yet is
// read from memory; one that could not be written, or put while more than MAX_UNWRITTEN bytes wait
// (the storage slower than the saves come), is a copy less (a matter of budget), and a line in the
// log. A written save's pages leave the page cache once on the storage (they are charged to the
// node's memory). Reading a save back (to answer for it, or to start from it) is on the loop's
// thread, one read of the whole file: once in a seat's loss.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "swarm/core/core.h"

struct DiskStore : Store {
	DiskStore(const std::string &dir, int id, const std::set<int> &first_stores);
	~DiskStore() override;		// writes what is still to be written first
	uint32_t inc = 0;
	std::vector<SaveHeld> held;	// the saves found at the start
	// told (from the writer's thread) of a save written in SLOW_WRITE_NS or more, or not written
	std::function<void(const std::string &)> log;
	static constexpr uint64_t SLOW_WRITE_NS = 100000000;
	static constexpr size_t MAX_UNWRITTEN = 16u << 20;

	std::set<int> seats() const;	// the seats whose shares it holds (from any thread)
	bool holds(int seat) const;	// ...
	void add_seat(int seat);	// a share copied in (the loop's thread)
	bool save_put(uint32_t conv, int seat, int32_t step, std::vector<char> &&data) override;
	bool save_get(uint32_t conv, int seat, int32_t step, std::vector<char> &data) override;
	void save_drop(uint32_t conv, int seat, int32_t step) override;
	size_t waiting() const;		// saves put and not written yet
	void flush();			// returns once every save put and drop before it is done
	// for the tests: the writer takes nothing more while held; the saves it has written
	void hold_writer(bool on);
	uint64_t written() const;

private:
	std::string dir;
	mutable std::mutex mu;		// stores
	std::set<int> stores;
	void set_stores(const std::set<int> &s);
	std::string save_path(uint32_t conv, int seat, int32_t step) const;

	// the writer's work, in order: a save to write (data) or a file to delete (no data). A save
	// dropped, or put again, before it is written is not written (its id is no longer the path's).
	struct Op {
		uint64_t id = 0;
		std::string path;
		std::shared_ptr<const std::vector<char>> data;
	};
	mutable std::mutex wmu;
	std::condition_variable wcv, done_cv;
	std::deque<Op> ops;
	std::map<std::string, std::pair<uint64_t, std::shared_ptr<const std::vector<char>>>> unwritten;
	size_t unwritten_bytes = 0;
	uint64_t next_id = 0, done_id = 0, n_written = 0;
	bool stop = false, held_ = false;
	std::thread writer;
	void write_loop();
};
