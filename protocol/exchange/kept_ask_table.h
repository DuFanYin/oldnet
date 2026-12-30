// The asks of other nodes for values that one local place does not have in memory. An ask is kept until the value is
// here, or will not come, or its asker has not repeated it for too long. The table only says which asks are finished
// and how; its owner acts on that.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/memory.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/local_values.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/pieces.h"
#include "protocol/transport/uplink.h"

namespace protocol {

// What an asker last said about one value. In one datagram it may ask for several ranges of its bytes.
struct KeptAsk {
	struct Range {
		uint32_t offset = 0, length = 0;
	};
	std::vector<Range> ranges;
	Time last_asked_at;
	Priority priority = Priority::step;
};

// The kept asks of one local place (LocalPlace). Their number is bounded, however many nodes ask, and each priority has
// its own quota: asks of one never take the room of another's.
class KeptAskTable {
public:
	// What becomes of an ask when it is looked at. waiting: it is kept. available: the value is here and can be
	// sent. expired: its asker has not repeated it for Timing::kept_ask_expires_after. unavailable: the value will
	// not come.
	enum class Outcome : uint8_t { waiting, available, expired, unavailable };
	struct EndedAsk {
		ValueName name;
		int32_t asker = no_node;
		KeptAsk kept_ask;
		Outcome outcome = Outcome::waiting;
	};

	KeptAskTable(const Env &env, const Verifier &verify, const LocalValues &local_values, LocalPlace local_place,
		const ByPriority<size_t> &max_counts);
	const KeptAsk *find(const ValueName &name, int32_t asker) const;  // nullptr: none is kept
	// Keeps an ask from `asker` that arrived at time `at`. Asks with the same time add up, since one datagram may
	// ask for several ranges; a later one replaces them. Returns false if the quota of its priority is full and
	// the ask is not in the table.
	bool add(const Ask &ask, int32_t asker, Time at);
	void drop_ask(const ValueName &name, int32_t asker);  // no effect if it is not kept
	// Removes and returns the finished asks, by name and then by asker. held_changed: the names that came to be
	// held or were dropped since the last call. node_record: this node's own.
	std::vector<EndedAsk> take_ended(
		const std::vector<ValueName> &held_changed, const NodeRecord &node_record, Time now);
	// Drops what `asker` asked about the steps of this request, and returns the names. Its asks for the request
	// itself and for tokens stay: its headers may still lack them.
	std::vector<ValueName> drop_step_asks(int32_t asker, const RequestId &request);
	// Drops all asks. Returns the asker and name of each.
	std::vector<std::pair<int32_t, ValueName>> clear();

	// ---- memory budget (max_memory_bytes)

	// How many asks for stored values to keep at each priority. Those of all together are as many as the pieces the
	// uplink sends in one retry interval: so they keep the uplink busy, even at one piece each, until an ask that
	// is not kept is repeated. Half of them are for background: a node that fills its log asks for the sums of many
	// steps at once, and one turned away goes to another node, which reads the same values once more.
	static ByPriority<size_t> max_counts_for_uplink(const Link &own_link, Duration retry_interval)
	{
		const double pieces =
			own_link.up_mbit * 1e6 / 8 * static_cast<double>(retry_interval.ns()) / 1e9 / piece_bytes;
		const auto share = [&](double part) { return static_cast<size_t>(std::ceil(pieces * part)); };
		return { { share(1.0 / 6), share(1.0 / 6), share(1.0 / 2), share(1.0 / 6) } };
	}
	static uint64_t max_memory_bytes(size_t max_count) { return max_count * kept_ask_bytes(); }
	// names_per_asker: the names one asker is sent pieces of at the same time. For each of its next
	// fetch_ahead_steps steps these are an input, the sum of the handoff, and one all-reduce's partial sum and sum,
	// whole or as a slice. kept_ask_bytes: what the budget counts for one kept ask.
	static constexpr uint64_t names_per_step = 4;
	static constexpr uint64_t names_per_asker = fetch_ahead_steps * names_per_step;
	// Its name's entry (as if each name had one asker), its own entry, and the ranges, which one datagram adds one
	// by one (PieceAssembly::max_missing_ranges at most).
	static uint64_t kept_ask_bytes()
	{
		return tree_entry_bytes<ByName::value_type> + tree_entry_bytes<ByAsker::value_type> +
			allocated_bytes(PieceAssembly::max_missing_ranges * sizeof(KeptAsk::Range));
	}

private:
	using ByAsker = std::map<int32_t, KeptAsk>;
	using ByName = std::map<ValueName, ByAsker>;

	// Of these names and all their slices, those that somebody asks for.
	std::set<ValueName> asked_names(const std::vector<ValueName> &names) const;
	void add_asked_slices(const ValueName &whole, std::set<ValueName> &asked) const;
	// is_here: the value is in memory for the ask's priority. will_be_here: see LocalValues::will_hold.
	Outcome outcome_of(const KeptAsk &ask, bool is_here, bool will_be_here, Time now) const;
	// Moves the ended asks for this name to `ended`. Returns the entry after it.
	ByName::iterator take_ended_for(
		ByName::iterator entry, const NodeRecord &node_record, Time now, std::vector<EndedAsk> &ended);
	// To verify: no ask in the table is finished.
	void verify_none_ended(const NodeRecord &node_record, Time now) const;

	const Env &env_;
	const Verifier &verify_;
	const LocalValues &local_values_;
	const LocalPlace local_place_;
	const ByPriority<size_t> max_counts_;
	ByName asks_;
	ByPriority<size_t> counts_;                         // how many asks of each priority are in asks_
	EarliestExpiry earliest_asked_at_;                  // no later than earliest_asked_at()
	CacheKey<LocalValues::WillHoldKey> will_hold_key_;  // as of the last time all asks were looked at
};

}  // namespace protocol
