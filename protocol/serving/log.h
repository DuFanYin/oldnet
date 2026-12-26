// A request's logs in a node's storage (LogId): at each stage the node served the request at, the values its steps of
// that stage took of others and made, each written as it comes to be held. A log is of the
// request and the stage alone, not of the lane, a run or a shard: the node keeps them all in one place (Logs), whether
// its lane runs the request now or not, as its storage keeps them whatever becomes of its memory. It is for making the
// tokens: it is dropped once the request's header has them all, or says that the request ended (protocol/serving/headers.h).
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/io/storage.h"

namespace protocol {

// A node begins a step while of the steps before it at most one is not written whole yet: with so many it waits for its
// storage, whatever else is there for the step. So the steps it computed and its storage has not written are no more
// than this (request_values_most), however slow the storage is, and a storage that keeps up never holds a step back: a
// log's write waits for a step's reads and a piece of another's read or write at most (device/storage.h, StorageTier),
// less than a step takes on a stage
constexpr int steps_unwritten_most = 2;

// The names of step i's values in a log, as the lane's recipe has them (none: past the request's last step); and by what
// they are so, the step aside: the shard, and the count of what the storage holds of the tables (while neither is other,
// a step's names are the same)
struct Cell {
	std::pair<int32_t, uint64_t> by;
	std::function<std::optional<std::vector<Name>>(int32_t)> names;
};

// Which values of a log are put, with no name kept of a step it is past: through `to`, every step's, as its cell had
// them then (the cells of the steps a span apart are alike but for the step: spans); and the names put besides (ahead).
// It is moved on a step at a time as it is asked how far it is, so each time is the work of the steps it moves; and until
// the name the next step was found to lack is put, it is not looked at again. What is put stays put: a log goes whole or
// not at all
class Reach {
public:
	bool has(const Name &n) const;
	void put(const Name &n);
	int32_t to(const Cell &cell);	// how far it is, moved on
	bool empty() const { return to_ == EMPTY && ahead_.empty(); }	// nothing is put
	void clear() { *this = Reach{}; }

private:
	struct Span {
		int32_t from;
		std::vector<Name> names;	// a step's, as of step 0, sorted
	};
	int32_t to_ = EMPTY;
	std::vector<Span> spans_;		// of the steps through to_, the first from step 0
	std::set<Name> ahead_;
	std::optional<Name> lacks_;		// a name of the step after to_ that is not put, as its cell was by by_ (none: not looked at since)
	std::pair<int32_t, uint64_t> by_;
	bool spanned(const Name &n) const;	// of a step through to_, its cell had n
};

// One log: which values are put, written or not (Reach); and those put and not written yet. It is the one list of them:
// what the storage is told and what the list says change together, here. Its own part of its stage's handoff a shard's
// nodes alone make: those of each shard are reached apart, so a node on another shard of the stage since is not
// taken to hold its own of the steps it made on the first
class Log {
public:
	explicit Log(const LogId &id) : id_(id) {}
	const LogId &id() const { return id_; }
	const std::map<Name, uint64_t> &putting() const { return putting_; }	// put, not yet written: with its bytes
	uint64_t putting_bytes() const { return putting_bytes_; }
	int steps_unwritten(int32_t before) const;	// ... the steps before `before` of which a value is so
	bool has(const Name &n) const;			// put, written or not
	bool puts(const Name &n) const { return putting_.count(n) > 0; }	// ... not written

	void found(const std::vector<Name> &names);	// the storage held them as the process started
	// a value comes to be held: put to the storage, unless it is written or being written (its bytes the same: its name's)
	void put(const Name &n, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &store);
	bool first_of(const Name &n) const;	// it holds none yet of those it is among: of what the stage logs alike, or of a shard's parts
	void wrote(const Name &n);			// ... is written
	void drop(NodeStorage &store);			// the request is over: all of it, written or not

	// Of a node on shard q, of the log's stage: how far it is put, as cell has each step's values
	LogTo to(int32_t q, const Cell &cell);
	bool empty() const;
	std::vector<int32_t> shards() const;		// whose parts of the handoff it holds
	uint64_t last_used = 0;		// the count of the uses of its node's logs as it was last one's (Logs::of)

private:
	LogId id_;
	Reach shared_;				// what every node of the stage logs alike
	std::map<int32_t, Reach> parts_;	// by shard, its part of the handoff
	std::map<Name, uint64_t> putting_;
	uint64_t putting_bytes_ = 0;
	Reach &reach(const Name &n);
	const Reach *reach(const Name &n) const;
};

// A node's logs: those its storage held as the process started, and each a run began since. Whether one is still
// for something is the request's header's to say (over: Headers alone calls it); until then it stays, another run of the
// request takes it up, and another node may need it of this one. A value of them is read off the storage once at a time,
// whoever wants it
class Logs {
public:
	void found(const std::vector<StoredLog> &stored);	// as the process starts (but the headers: Headers::found)
	// a value of the log comes to be held (Log::put), which is made, if none
	void put(const LogId &id, const Name &n, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &store);
	// counts the changes of which they are, the last used first, and of which shards' parts each holds: what is made of
	// these is made again past it
	uint64_t changes() const { return changes_; }
	std::vector<const Log *> latest() const;	// every one, that of which a value came to be held last first
	const Log *find(const LogId &id) const;		// (null: none)
	Log *find(const LogId &id);
	// nothing of r, nor of any earlier request of its requester, is to be made any more: each of their stages' logs go
	void over(const RequestId &r, NodeStorage &store);
	// the log a value of this name is in, written or being written: of any stage (null: none)
	const Log *holder(const Name &n) const;
	uint64_t putting_bytes() const;			// of every log: put, not yet written
	// A value of a log read off the storage (step: a step of the node waits for it), unless one is being read: whether
	// one is, now (none, if no log holds it). read_done: the storage answered, of log id. False: it could not read a
	// value the log holds still, and so is a storage to be trusted no more (NodeStorage::restart_emptied); one of a log
	// dropped meanwhile is of a request over, and nothing
	bool read(const Name &n, bool step, NodeStorage &store);
	bool reads(const Name &n) const { return reading_.count(n) > 0; }
	bool read_done(const LogId &id, const Name &n, bool ok);
	// counts the times a value a log held was let go of, dropped with its log: what says a value held may be held no
	// more
	uint64_t losses() const { return losses_; }
	const std::map<LogId, Log> &all() const { return logs_; }

private:
	Log &of(const LogId &id);	// made, if none, and the last used
	std::map<LogId, Log> logs_;
	std::set<Name> reading_;	// what is being read
	uint64_t losses_ = 0, uses_ = 0, changes_ = 0;
};

}	// namespace protocol
