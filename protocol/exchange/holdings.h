// Where a value is on this node for one that asks it, and how it is got for them. A name is asked of one of three
// holdings: the run (its memory and its request's header), the stored weights and tables, or the logs and headers in
// storage. Kept: what is read of the storage for others, of the weights and of the logs (Reads).
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/placement.h"
#include "protocol/exchange/reads.h"
#include "protocol/io/storage.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/jobs.h"
#include "protocol/serving/log.h"
#include "protocol/serving/residence.h"
#include "protocol/serving/run.h"
#include "protocol/serving/values.h"

namespace protocol {

enum class Holding : uint8_t { weights, logs, run };
constexpr size_t holdings = 3;

class Holdings {
public:
	// changes: the node's change list, where what is read from the storage for others is recorded as it arrives
	Holdings(const Env &env, const Lane &lane, Headers &headers, Logs &logs, const Residence &res, const Placement &placement, NodeStorage &store,
		 Changes &changes)
		: env_(env), lane_(lane), headers_(headers), logs_(logs), res_(res), placement_(placement), store_(store),
		  weight_reads_(env.terms.range_bytes, changes.read_weights), log_reads_(env.terms.range_bytes, changes.read_logs)
	{
	}
	void run_changed(Jobs *jobs) { jobs_ = jobs; }	// the lane's run was replaced, or ended (nullptr: there is none)

	// The holding a name is asked of (none: nothing of it is here, nor will be). Of no request: the weights, if the
	// name is of what a storage holds. Of a request: the run, if the lane computes it and can give the value now;
	// else the logs and headers, if one holds it or it is read of them already; else the run, if the lane computes it.
	std::optional<Holding> of(const Name &n) const;
	// The value's bytes, shared with the pieces that wait for the link up (nullptr: they are not in memory). Of the
	// storage's: as read for askers of this class. A slice of what is held whole is cut of it.
	Values::Bytes gives(Holding c, const Name &n, Class of) const;
	// The storage holds it, to be read when asked: of a slice, the whole it is cut from.
	bool stores(Holding c, const Name &n) const;
	// Whether it makes n once it is asked for, and so has it for who asks as it has what it reads: the head's part of
	// its shard, its weights loaded. (Of the request its lane computes: a name of another request is not the run's,
	// by `of`.) Without one of the three it would say it has what it cannot give.
	bool made_when_asked(Holding c, const Name &n) const;
	// Whether the holding is to have a value it lacks. The run: it reads or makes the value for an asker, or makes it
	// as it goes on, by what the node says of itself (self) and by its lane's record. The others: what their storage
	// holds.
	bool will_have(Holding c, const Self &self, const Name &n) const;
	// The key of will_have: everything it goes by, for every name of the holding.
	struct WillHave {
		int32_t shard;
		bool loaded, request;
		LaneRecord rec;
		uint64_t stored, placed;
		bool operator==(const WillHave &) const = default;
	};
	WillHave will_have_by(Holding c, const Self &self) const;

	// Node `from` asks for n, which is not in memory: what the storage holds is queued to be read, what the run makes
	// for askers becomes one of its jobs.
	void start(Holding c, const Name &n, int32_t from, Class of, uint64_t now);
	// Pieces of n were given to node `from`: what was read is held a while longer, and what the run made for askers
	// counts as asked for again.
	void gave(Holding c, const Name &n, int32_t from, Class of, uint64_t now);
	// Drops what was read and has been given, and starts the reads asked of the storage in their turn: for the
	// logs, then for the weights.
	void read(uint64_t now);
	// The storage read one, or could not.
	void weights_read(const Name &range, bool ok, std::vector<char> &&data, uint64_t now);
	void log_read(const Name &n, bool ok, std::vector<char> &&data, uint64_t now);

	const Reads &weight_reads() const { return weight_reads_; }
	const Reads &log_reads() const { return log_reads_; }
	uint64_t held_bytes() const { return weight_reads_.bytes() + log_reads_.bytes(); }	// of what is read for others
	// Memory budget of what is read for others (Node::held_most). Weights: for a shard's first copy, and for one
	// more copy. Logs: for what a step waits for, and for what a log is filled with. (A slice cut from a value read
	// is held only by its pieces waiting on the uplink: Uplink::outbox_most.)
	static uint64_t read_most(const Terms &t) { return 2 * (2 * Reads::three * (t.range_bytes + value_held)); }

private:
	const Env &env_;
	const Lane &lane_;
	Headers &headers_;	// a value of theirs is read of the storage through them, as is one of a log
	Logs &logs_;
	const Residence &res_;
	const Placement &placement_;
	NodeStorage &store_;
	Jobs *jobs_ = nullptr;	// what the run makes for askers (while there is a run)
	Reads weight_reads_;	// ranges of its shard's weights, and of those that are only one more copy; and of tables
	Reads log_reads_;	// values of logs and headers, each whole

	Values::Bytes run_gives(const Name &n) const;
	Values::Bytes log_gives(const Name &n, Class of) const;
};

}	// namespace protocol
