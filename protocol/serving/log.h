// A request's logs in a node's storage (LogId): at each stage the node served the request at, the values its steps of
// that stage took of others and made, each written as it comes to be held, until the request is over. A log is of the
// request and the stage alone, not of a lane, a run or a shard: the node keeps them all in one place (Logs), whether a
// lane runs the request now or not, as its storage keeps them whatever becomes of its memory; a log is dropped once a
// lane says its request is over.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/io/storage.h"

namespace protocol {

// The names of step i's values in a log, as a lane's recipe has them (none: past the request's last step)
using Cell = std::function<std::optional<std::vector<Name>>(int32_t)>;

// Which values of a log are put, with no name kept of a step it is past: through `to`, every step's, as its cell had
// them then (the cells of the steps a span apart are alike but for the step: spans); then, through `hi` (past `to`
// once a value it was past could not be read), every step's but those lost (holes); and the names put besides (ahead).
// It is moved on a step at a time as it is asked how far it is, so each time is the work of the steps it moves
class Reach {
public:
	bool has(const Name &n) const;
	void put(const Name &n);
	void lost(const Name &n);		// it was put, and is lost: the steps from its own on are not whole
	int32_t to(const Cell &cell, int32_t most);	// how far it is, moved on through step `most` at most
	void clear() { *this = Reach{}; }

private:
	struct Span {
		int32_t from;
		std::vector<Name> names;	// a step's, as of step 0, sorted
	};
	int32_t to_ = EMPTY, hi_ = EMPTY;
	std::vector<Span> spans_;		// of the steps through hi_, the first from step 0
	std::map<int32_t, std::set<Name>> holes_;	// by step, of the steps through hi_
	std::set<Name> ahead_;
	bool spanned(const Name &n) const;	// of a step through hi_, its cell had n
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
	bool has(const Name &n) const;			// put, written or not
	bool puts(const Name &n) const { return putting_.count(n) > 0; }	// ... not written

	void found(const std::vector<Name> &names);	// the storage held them as the process started
	// a value comes to be held: put to the storage, unless it is written or being written (its bytes the same: its name's)
	void put(const Name &n, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &store);
	void wrote(const Name &n);			// ... is written
	void unreadable(const Name &n);			// ... could not be read: the log holds it no more
	void drop(NodeStorage &store);			// the request is over: all of it, written or not

	// Of a node on shard q, of the log's stage: the last step from the first on through which every step's values are
	// put, as cell has them (EMPTY: not the first's)
	int32_t to(int32_t q, const Cell &cell);

private:
	LogId id_;
	Reach shared_;				// what every node of the stage logs alike
	std::map<int32_t, Reach> parts_;	// by shard, its part of the handoff
	std::map<Name, uint64_t> putting_;
	uint64_t putting_bytes_ = 0;
	Reach &reach(const Name &n);
	const Reach *reach(const Name &n) const;
};

// A node's logs: those its storage held as the process started, and each a lane's run began since. Whether one is still
// for something is the lanes' to be told: told its request is over, a lane drops it; told of nothing else it stays,
// another run of the request takes it up, and another node may need it of this one. A value of them is read off the
// storage once at a time, whoever wants it
class Logs {
public:
	void found(const std::vector<StoredLog> &stored);	// as the process starts
	Log &of(const LogId &id);			// made, if none: a value of it comes to be held
	const Log *find(const LogId &id) const;		// (null: none)
	Log *find(const LogId &id);
	void over(const RequestId &r, NodeStorage &store);	// a lane is told r is over: each of its stages'
	// the log a value of this name is in, written or being written: of any stage (null: none)
	const Log *holder(const Name &n) const;
	uint64_t putting_bytes() const;			// of every log: put, not yet written
	// A value of a log read off the storage (step: a step of the node waits for it), unless one is being read: whether
	// one is, now (none, if no log holds it). read_done: the storage answered, of log id; a value it could not read
	// the log holds no more
	bool read(const Name &n, bool step, NodeStorage &store);
	bool reads(const Name &n) const { return reading_.count(n) > 0; }
	void read_done(const LogId &id, const Name &n, bool ok);
	// counts the times a value a log held was let go of (dropped with its log, or not read): what says a value held
	// may be held no more
	uint64_t losses() const { return losses_; }
	const std::map<LogId, Log> &all() const { return logs_; }

private:
	std::map<LogId, Log> logs_;
	std::set<Name> reading_;	// what is being read
	uint64_t losses_ = 0;
};

}	// namespace protocol
