// A request's logs in a node's storage: for each stage at which the node served the request, the values its steps there
// took from others and made, each written when it comes to be held. A log serves to make the tokens: it is dropped once
// the request's header has them all, or says the request ended.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/io/storage.h"

namespace protocol {

// Backpressure from the storage: a node begins a step only while at most one earlier step is not yet written whole;
// with this many it waits for its storage, whatever else is ready for the step. So the steps computed and not yet
// written never exceed this, however slow the storage is (request_values_most counts on it), and a storage that keeps
// up never holds a step back: a log's write waits for one step's reads and one piece of another read or write at most
// (device/storage.h, StorageTier), which is less than a step takes on a stage.
constexpr int steps_unwritten_most = 2;

// names(i): the names of step i's values in a log, by the lane's recipe (nullopt: i is past the request's last step).
// by: what the names depend on besides the step: the shard, and the version of what the storage holds of the tables.
// While `by` is the same, a step's names are the same.
struct Cell {
	std::pair<int32_t, uint64_t> by;
	std::function<std::optional<std::vector<Name>>(int32_t)> names;
};

// Which values of a log have been put, without keeping names per completed step: every value of every step through
// `to`, as its cell listed them at the time (kept as spans: runs of steps whose names differ only in the step), and the
// single names put beyond that (ahead). to() advances a step at a time when it is asked, so each call costs the steps
// it advances; and until the name the next step was found to lack has been put, it does not look again. Nothing is ever
// removed: a log is dropped whole or not at all.
class Reach {
public:
	bool has(const Name &n) const;
	void put(const Name &n);
	// the last step put whole (EMPTY: none), after advancing. When verifying, a step not looked at again is: it is to
	// lack the name it was found to lack, before any other
	int32_t to(const Cell &cell, const Verifier &verify);
	bool empty() const { return to_ == EMPTY && ahead_.empty(); }	// nothing has been put
	void clear() { *this = Reach{}; }

private:
	struct Span {
		int32_t from;
		std::vector<Name> names;	// one step's names with the step set to 0, sorted
	};
	int32_t to_ = EMPTY;
	std::vector<Span> spans_;		// covering the steps through to_; the first starts at step 0
	std::set<Name> ahead_;
	// a name of step to_ + 1 that is not put, found with the cell at by_ (nullopt: not looked since)
	std::optional<Name> lacks_;
	OnChange<std::pair<int32_t, uint64_t>> by_;
	bool spanned(const Name &n) const;	// n is of a step through to_ and that step's cell listed it
};

// One log: which values have been put, written or not (Reach), and which are put and not yet written. This is the only
// list of the latter: it and what the storage is told change together, here. A shard's own partial sums of its stage's
// handoff are tracked per shard, because only that shard's nodes make them: a node that moved to another shard of the
// stage must not be taken to hold the new shard's for the steps it computed on the old one.
class Log {
public:
	explicit Log(const LogId &id) : id_(id) {}
	const LogId &id() const { return id_; }
	// put and not yet written, with each value's size
	const std::map<Name, uint64_t> &putting() const { return putting_; }
	uint64_t putting_bytes() const { return putting_bytes_; }
	int steps_unwritten(int32_t before) const;	// how many steps before `before` have a value not yet written
	bool has(const Name &n) const;			// put, written or not
	bool puts(const Name &n) const { return putting_.count(n) > 0; }	// ... not written

	void found(const std::vector<Name> &names);	// the storage held these when the process started
	// A value comes to be held: it is handed to the storage, unless it is written or being written already (the
	// bytes are then the same: the name's).
	void put(const Name &n, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &store);
	// the log has none yet of n's group: the stage's shared values, or one shard's parts
	bool first_of(const Name &n) const;
	void wrote(const Name &n);			// the storage wrote it
	void drop(NodeStorage &store);			// the request is over: the whole log goes, written or not

	// How far the log is complete for a node on shard q of the log's stage, with each step's values as `cell` lists
	// them.
	LogTo to(int32_t q, const Cell &cell, const Verifier &verify);
	bool empty() const;
	std::vector<int32_t> shards() const;		// the shards whose handoff parts it holds
	uint64_t last_used = 0;		// the value of Logs' use counter when this log was last used

private:
	LogId id_;
	Reach shared_;				// the values every node of the stage logs alike
	std::map<int32_t, Reach> parts_;	// by shard: its partial sums of the handoff
	std::map<Name, uint64_t> putting_;
	uint64_t putting_bytes_ = 0;
	Reach &reach(const Name &n);
	const Reach *reach(const Name &n) const;
};

// A node's logs: those its storage held when the process started and those runs began since. Whether a log is still
// needed is for the request's header to say (over is called by Headers alone); until then it stays: another run of the
// request resumes it, and another node may need it from this one. A value is read from storage by one read at a time,
// whoever wants it.
class Logs {
public:
	// at process start; headers are not taken here (Headers::found)
	void found(const std::vector<StoredLog> &stored);
	// A value of log `id` comes to be held (Log::put); the log is created if there is none.
	void put(const LogId &id, const Name &n, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &store);
	// Version of: which logs there are, their order by last use, and which shards' parts each holds. What is
	// derived from these is recomputed when it changes.
	uint64_t changes() const { return changes_; }
	std::vector<const Log *> latest() const;	// all logs, the most recently used first
	const Log *find(const LogId &id) const;		// (null: none)
	Log *find(const LogId &id);
	// Request r and every earlier request of its requester are over: their logs at every stage are dropped.
	void over(const RequestId &r, NodeStorage &store);
	// The log that holds a value of this name, written or being written, at any stage (null: none).
	const Log *holder(const Name &n) const;
	uint64_t putting_bytes() const;			// over all logs: put and not yet written
	int steps_unwritten() const;			// ... the steps of which a value is not yet written
	// read: starts reading a value from storage unless a read of it is in progress (step: a step of this node waits
	// for it). Returns whether a read is in progress now (false: no log holds the value). read_done: the storage
	// answered, for log `id`. Returns false if it could not read a value the log still holds: the storage can no
	// longer be trusted (NodeStorage::restart_emptied). A failed read from a log dropped meanwhile is of a request
	// that is over, and means nothing.
	bool read(const Name &n, bool step, NodeStorage &store);
	bool reads(const Name &n) const { return reading_.count(n) > 0; }
	bool read_done(const LogId &id, const Name &n, bool ok);
	// Version of losses: one more each time a log is dropped with the values it held. Whatever recorded that a
	// value is held must check again after it.
	uint64_t losses() const { return losses_; }
	const std::map<LogId, Log> &all() const { return logs_; }

private:
	Log &of(const LogId &id);	// the log, created if there is none, and marked as the last used
	std::map<LogId, Log> logs_;
	std::set<Name> reading_;	// reads in progress
	uint64_t losses_ = 0, uses_ = 0, changes_ = 0;
};

// The shards node `id` is to be asked for what was made there though it is on them no more, by the logs its storage
// holds (a process started again has them as the one before): each shard whose parts of the handoff a log has; and of a
// log with none (the last stage's, or one filled alone) its stage's first, for the stage is what is asked for what its
// nodes log alike, unless the stage is the node's own (its home's, or that of `shard`, which it is on; -1: on none).
// Those of the logs used last first.
std::vector<int32_t> shards_logged(const Layout &layout, int32_t id, int32_t shard, const Logs &logs);

}	// namespace protocol
