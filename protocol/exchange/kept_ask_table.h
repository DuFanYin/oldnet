// The asks of other nodes for values that one local store does not have in memory yet. An ask is kept until the value
// is here, or will not come any more, or its asker has not repeated it for too long. The table only says which asks are
// finished and how; its owner acts on that.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/local_values.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

// What an asker last said about one value. In one datagram it may ask for several ranges of its bytes.
struct KeptAsk {
	struct Range {
		uint32_t offset = 0, length = 0;
	};
	std::vector<Range> ranges;
	uint64_t last_asked_at = 0;
	Priority priority = Priority::step;  // what its asker wants it for (Ask::priority)
};

// The kept asks of one local store (LocalStore). Their number is bounded, however many nodes ask.
class KeptAskTable {
public:
	// What becomes of an ask when it is looked at. waiting: it is kept. available: the value is here and can be
	// sent. expired: its asker has not repeated it for Timing::kept_ask_expires_after. unavailable: the value will
	// not come any more.
	enum class Outcome : uint8_t { waiting, available, expired, unavailable };
	struct FinishedAsk {
		ValueName name;
		int32_t asker = no_node;
		KeptAsk kept_ask;
		Outcome outcome = Outcome::waiting;
	};

	KeptAskTable(const Env &env, const Verifier &verify, const LocalValues &local_values, LocalStore store,
		size_t max_count);
	size_t max_count() const { return max_count_; }
	size_t count() const { return count_; }
	const KeptAsk *find(const ValueName &name, int32_t asker) const;  // nullptr: none is kept
	// Keeps an ask that `asker` sent at time `at`. Asks with the same time add up, since one datagram may ask for
	// several ranges; a later one replaces them. Returns false if the table is full and the ask is not in it.
	bool add(const Ask &ask, int32_t asker, uint64_t at);
	void drop_ask(const ValueName &name, int32_t asker);  // no effect if it is not kept
	// Removes and returns the finished asks, by name and then by asker. held_changed: the names that came to be
	// held or were dropped since the last call. node_record: this node's own.
	std::vector<FinishedAsk> take_finished(
		const std::vector<ValueName> &held_changed, const NodeRecord &node_record, uint64_t now);
	// Drops what `asker` asked about the steps of this request, and returns the names. Its asks for the request
	// itself and for tokens stay: its headers may still lack them.
	std::vector<ValueName> drop_step_asks(int32_t asker, const RequestId &request);
	// Drops all asks. Returns the asker and name of each.
	std::vector<std::pair<int32_t, ValueName>> clear();

	// ---- memory budget (max_memory_bytes)

	// How many asks for stored values to keep: as many as the pieces the uplink sends in one retry interval. An ask
	// that is not kept is repeated by then, and until then the kept ones keep the uplink busy, even at one piece
	// each.
	static size_t max_count_for_uplink(const Link &own_link, uint64_t retry_interval)
	{
		return std::max<size_t>(
			1, (size_t)(own_link.up_mbit * 1e6 / 8 * (double)retry_interval / 1e9 / piece_bytes));
	}
	static uint64_t max_memory_bytes(size_t max_count) { return max_count * kept_ask_bytes; }
	// names_per_asker: the names one asker is sent pieces of at the same time. For each of its next
	// fetch_ahead_steps steps these are an input, the sum of the handoff, and one all-reduce's partial sum and sum,
	// whole or as a slice. kept_ask_bytes: a kept ask with its map entries and its ranges.
	static constexpr uint64_t names_per_step = 4;
	static constexpr uint64_t names_per_asker = fetch_ahead_steps * names_per_step;
	static constexpr uint64_t kept_ask_bytes = 160;

private:
	using ByAsker = std::map<int32_t, KeptAsk>;
	using ByName = std::map<ValueName, ByAsker>;

	// Of these names and all their slices, those that somebody asks for.
	std::set<ValueName> asked_names(const std::vector<ValueName> &names) const;
	void add_asked_slices(const ValueName &whole, std::set<ValueName> &asked) const;
	// is_here: the value is held, for the ask's priority. will_be_here: see LocalValues::will_hold.
	Outcome outcome_of(const KeptAsk &ask, bool is_here, bool will_be_here, uint64_t now) const;
	// Moves the finished asks for this name to `finished`. Returns the entry after it.
	ByName::iterator take_finished_for(ByName::iterator entry, const NodeRecord &node_record, uint64_t now,
		std::vector<FinishedAsk> &finished);
	uint64_t earliest_asked_at() const;  // no_time: no ask is kept
	// To verify: no ask in the table is finished.
	void verify_none_finished(const NodeRecord &node_record, uint64_t now) const;

	const Env &env_;
	const Verifier &verify_;
	const LocalValues &local_values_;
	const LocalStore store_;
	const size_t max_count_;
	ByName asks_;
	size_t count_ = 0;
	EarliestExpiry earliest_asked_at_;                  // no later than earliest_asked_at()
	CacheKey<LocalValues::WillHoldKey> will_hold_key_;  // as of the last time all asks were looked at
};

}  // namespace protocol
