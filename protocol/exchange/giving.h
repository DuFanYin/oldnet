// The giving side: what is done with what others ask of this node. An ask is answered by where its value is here
// (holdings), kept if the value is yet to come, and given once it is here. Its state: one table of kept asks per
// holding (Give), and what was read from the storage for others, of the weights and of the logs (Reads).
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/placement.h"
#include "protocol/exchange/give.h"
#include "protocol/exchange/holdings.h"
#include "protocol/exchange/reads.h"
#include "protocol/io/storage.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/jobs.h"
#include "protocol/serving/log.h"
#include "protocol/serving/residence.h"
#include "protocol/serving/run.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

class Giver {
public:
	// changes: the node's change list, where what is read from the storage for others is recorded as it arrives
	Giver(const Env &env, const Switches &switches, const Verifier &verify, const Evidence &ev, const Placement &placement, Uplink &up, const Lane &lane,
	      Headers &headers, Logs &logs, const Residence &res, NodeStorage &store, Changes &changes);

	// Answers a datagram's asks, each by the holding its name is asked of: one answer per value (a value's asks,
	// one per run of missing pieces, come one after another). When the sender says the asks it left here are as
	// before (AsBefore): they are, if as many are kept for it as it says, with that digest, checked before this
	// datagram's asks are taken; then each counts as said again by name. self: what the node says of itself, as of
	// its last settle.
	struct Said {
		std::vector<Answer> answers;
		std::optional<AsBefore::Answer> as_before;
	};
	Said answer(const Datagram &d, const Self &self, uint64_t now);
	// Node `from` no longer computes request r: its asks for r's step values and logs are dropped from whichever
	// holding kept them. (Not those for the request itself and its tokens: its header may still lack them.)
	void let_go(int32_t from, const RequestId &r);
	// Examines the asks holding c keeps: each is answered once the value is here, or dropped three poll periods
	// after it was last said, or once the value is to be had no more. held_changed: the names whose being held
	// changed since this holding was last examined. Returns the askers of the asks dropped because the value is to
	// be had no more: each must be told so at once.
	std::set<int32_t> kept(Holding c, const std::vector<Name> &held_changed, const Self &self, uint64_t now);
	// The lane's run was replaced, or ended: the asks the run kept are dropped, with their positions on the uplink.
	// jobs: the run's (nullptr: there is no run).
	void run_changed(Jobs *jobs);
	// Drops what was read and has been given, and starts the reads asked of the storage in their turn: for the
	// logs, then for the weights.
	void read(uint64_t now);
	// The storage read one, or could not.
	void weights_read(const Name &range, bool ok, std::vector<char> &&data, uint64_t now);
	void log_read(const Name &n, bool ok, std::vector<char> &&data, uint64_t now);

	const Give &asks(Holding c) const { return give_[(size_t)c]; }
	const Reads &weight_reads() const { return weight_reads_; }
	const Reads &log_reads() const { return log_reads_; }
	// of what is read for others
	uint64_t held_bytes() const { return weight_reads_.bytes() + log_reads_.bytes(); }
	// Memory budget of what is read for others (Node::held_most). Weights: for a shard's first copy, and for one
	// more copy. Logs: for what a step waits for, and for what a log is filled with. (A slice cut from a value read
	// is held only by its pieces waiting on the uplink: Uplink::outbox_most.)
	static uint64_t read_most(const Terms &t) { return 2 * (2 * Reads::three * (t.range_bytes + value_held)); }

private:
	const Env &env_;
	const Switches &switches_;
	const Verifier &verify_;
	const Evidence &ev_;
	const Placement &placement_;
	Uplink &up_;
	const Lane &lane_;
	Headers &headers_;
	Logs &logs_;
	const Residence &res_;
	NodeStorage &store_;
	Jobs *jobs_ = nullptr;
	std::array<Give, holdings> give_;	// by Holding
	// ranges read from the storage for others: of its shard's weights, and of those that are only one more copy
	Reads weight_reads_;
	Reads log_reads_;	// values of logs and headers read for others, each whole

	// ---- where a value is here, by holding (holdings.h)
	Values::Bytes to_give(Holding c, const Name &n, Class of) const;
	bool stores(Holding c, const Name &n) const;
	bool will_have(Holding c, const Self &self, const Name &n) const;
	Give::WillHave will_have_by(Holding c, const Self &self) const;
	// A window of a held value was given to node `from`: a value the run made for askers counts as asked for again
	// (Jobs::asked).
	void gave(Holding c, const Name &n, int32_t from, Class of, uint64_t now);
	// Starts getting n for an asker: what the holding reads from its storage is queued to be read; what the run
	// makes becomes one of its jobs.
	void make_for(Holding c, const Name &n, int32_t from, Class of, uint64_t now);

	Answer answer(Holding c, const Ask &a, int32_t from, const Self &self, uint64_t now);
	void as_before(Holding c, int32_t from, const Self &self, uint64_t now);
	uint32_t give(Holding c, int32_t to, const Ask &a, const Values::Bytes &b, uint64_t at, Class of, uint64_t now);
};

}	// namespace protocol
