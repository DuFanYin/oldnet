// Kept asks (Optimizations::kept_asks). A value that no node is known to hold is asked of the node that will
// produce it. That node keeps the ask and sends the value the moment it has it.
//
// That a node will produce a value is a forecast, so it decides only where an ask waits. A node that is known to hold
// the value is always asked first, and while an ask waits, the asker goes on looking for other holders.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/memory.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/fetcher.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/hooks.h"
#include "protocol/exchange/kept_ask_table.h"
#include "protocol/exchange/local_values.h"
#include "protocol/membership/peer_records.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/request_headers.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// The fetching side: which node each ask is left with, and what that node said about it. A kept ask is repeated only if
// there is something new to tell the node, or after a refresh interval. The asks kept by one node are repeated
// together, and then one message may replace them (KeptAskRefresh).
class KeptAskFetcher : public FetchHook {
public:
	// fetcher: the one whose asks these are.
	KeptAskFetcher(const Env &env, const PeerRecords &peer_records, const Lane &lane,
		const HostedShard &hosted_shard, const RequestHeaders &headers, const Fetcher &fetcher);
	// Memory budget, for so many names asked for (Fetcher::max_asked_names). Per name: its KeptAskState, the name
	// once more under the node that keeps it, and a node in each of the four tables by node (each name is asked of
	// one node). Per stage: one step.
	static uint64_t bytes_per_name()
	{
		return tree_entry_bytes<std::pair<const ValueName, KeptAskState>> + tree_entry_bytes<ValueName> +
			tree_entry_bytes<std::pair<const int32_t, std::set<ValueName>>> +
			tree_entry_bytes<decltype(unconfirmed_digests_)::value_type> +
			2 * tree_entry_bytes<decltype(refreshed_nodes_)::value_type>;
	}
	static uint64_t max_memory_bytes(const Layout &layout, uint64_t names)
	{
		return names * bytes_per_name() + static_cast<uint64_t>(layout.G) * sizeof(int32_t);
	}
	ProducerChoice choose_producer(
		LocalPlace local_place, const MissingValue &missing_value, const FetchState &fetch, Time now) override;
	ExtraSearch find_extra_search(
		LocalPlace local_place, const MissingValue &missing_value, const FetchState &fetch, Time now) override;
	std::vector<Ask> take_asks_to_repeat(LocalPlace local_place, const MissingValue &missing_value,
		const FetchState &fetch, bool says_something_new, Time now) override;
	std::map<int32_t, CombinedRefresh> take_refreshes() override;
	void on_answer(LocalPlace local_place, const Answer &answer, const AnswerSource &source) override;
	void on_answer(const KeptAskRefresh::Answer &answer, const AnswerSource &source) override;
	std::vector<Deadline> on_piece(LocalPlace local_place, const ValueName &name,
		const FetchTable::PieceResult &result, int32_t sender, Time now) override;
	std::vector<Deadline> on_value_put(const ValueName &name, Time now) override;
	void on_nodes_changed(const std::vector<int32_t> &nodes) override;
	void on_fetch_ended(LocalPlace local_place, const ValueName &name) override;
	void on_run_changed() override;

private:
	// What is known of one ask besides its FetchState.
	struct KeptAskState {
		// The last answer in which a node said that it keeps the ask. echo is no_time if none did, or if a
		// piece of the value came since. It counts only while the ask is with that node (is_ask_kept_by). Only
		// set_kept_answer replaces it.
		AnswerSource kept_answer;
		// The value is late from this time on, because one produced at the same point of the step has come
		// (no_time: none has).
		Time late_at;
		Time searched_at;  // when another holder was last looked for
		// When a search first found another node to hold the value by its record (no_time: the last search
		// found none).
		Time holder_seen_at;

		// Until when the ask need not be repeated: answer_lifetime after kept_answer, but not once the value is
		// late.
		Time suspended_until(Duration answer_lifetime) const;
	};
	// What a node is to a value it does not hold. not_producer: it is not expected to produce it. unconfirmed: it
	// stands in for a failed counterpart, and nothing fresh is known of it (Holders::is_stand_in). later, soon: it
	// is expected to produce it. The order matters: a greater preference is preferred.
	enum class ProducerPreference : uint8_t { not_producer, unconfirmed, later, soon };
	struct PreferredProducer {
		int32_t node = no_node;
		ProducerPreference preference = ProducerPreference::not_producer;
	};

	// By the node's record (Graph::will_produce).
	ProducerPreference preference_by_record(int32_t node, const ValueName &name, Time now) const;
	// The preference for a node of which nothing fresh is known, or which is unresponsive.
	ProducerPreference preference_for_silent_node(
		int32_t node, const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	ProducerPreference preference_to_leave_ask_with(
		int32_t node, const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	// The node to leave the ask with (its node is no_node: none).
	PreferredProducer find_producer(const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	bool is_producer_behind(const MissingValue &missing_value, const FetchState &fetch, Time now) const;
	int32_t last_produced_step(int32_t stage) const;
	void record_produced(int32_t shard, int32_t step);  // a node on this shard computed this step
	static bool is_ask_kept_by(int32_t node, const KeptAskState &kept_ask, const FetchState &fetch);
	// The asks that the node keeps, by name.
	std::vector<std::pair<ValueName, const FetchState *>> fetches_kept_by(
		int32_t node, LocalPlace local_place) const;
	void set_kept_answer(LocalPlace local_place, const ValueName &name, const AnswerSource &answer);
	// The names of all asks this node keeps. nullopt: one message cannot replace them, because one has something
	// new to say, or was kept in another incarnation of the node.
	std::optional<std::set<ValueName>> names_to_refresh(int32_t node) const;

	const Env &env_;
	const PeerRecords &peer_records_;
	const Lane &lane_;
	const HostedShard &hosted_shard_;
	const RequestHeaders &request_headers_;
	const Fetcher &fetcher_;

	// By LocalPlace, then by name asked for.
	ByLocalPlace<std::map<ValueName, KeptAskState>> states_;
	// By LocalPlace, then by node: the names whose kept_answer is that node's.
	ByLocalPlace<std::map<int32_t, std::set<ValueName>>> names_by_keeping_node_;
	// By stage: the farthest step known to be computed there, over all that nodes said during the run. A node whose
	// KV cache includes a step proves the step for its own stage and for every earlier one, so an earlier stage is
	// never behind a later one. This never goes back: a step once computed stays so, whatever becomes of the node.
	IndexedVector<int32_t> produced_through_;
	// The nodes that were sent a refresh and have not confirmed it, each with the digest sent.
	std::map<int32_t, uint32_t> unconfirmed_digests_;
	// Since the last take_refreshes: the nodes whose kept asks were repeated because their refresh interval was
	// over, and the nodes that were sent an ask that says something new.
	std::set<int32_t> refreshed_nodes_;
	std::set<int32_t> nodes_told_something_new_;
};

// The providing side: the asks others left here for what the lane's run will produce. They have a quota of their own,
// so that they do not keep out the asks for what the node has. An ask beyond the quota is not kept, and the answer does
// not say that it is.
class KeptAskProvider : public ProvideHook {
public:
	KeptAskProvider(const Env &env, const Verifier &verify, const LocalValues &local_values);
	bool try_keep(const Ask &ask, int32_t asker, const NodeRecord &node_record, const AskTimes &times) override;
	void drop_ask(const ValueName &name, int32_t asker) override;
	RefreshResult check_refresh(const KeptAskRefresh &refresh, int32_t asker) const override;
	std::vector<KeptAskTable::EndedAsk> take_ended(
		const std::vector<ValueName> &held_changed, const NodeRecord &node_record, Time now) override;
	void drop_step_asks(int32_t asker, const RequestId &request) override;
	void on_run_changed() override;

	// The asks `asker` left here, as one refresh.
	KeptAskRefresh expected_refresh_from(int32_t asker) const;

	// As many asks as this node gets if it is the only one left on its shard, so that every node of a shard that
	// takes its values has it as counterpart. The other shards of its stage ask for its partial sum and its slice
	// of the sum, for each all-reduce of two steps. The next stage's shards ask for its stage output and its
	// partial sum of the handoff, for the step they compute and the fetch_ahead_steps after it. One node of each
	// shard asks at Priority::step, the one it is the counterpart of alone, and the others at unpaired_step.
	static ByPriority<size_t> max_counts(const Layout &layout, const GroupConfig &group_config);
	// Memory budget: each ask, its name once more in names_by_asker_, and as many askers as there are asks at most.
	static uint64_t max_memory_bytes(const Layout &layout, const GroupConfig &group_config)
	{
		const ByPriority<size_t> counts = max_counts(layout, group_config);
		const uint64_t asks = std::accumulate(counts.items.begin(), counts.items.end(), uint64_t{ 0 });
		const uint64_t askers = std::min<uint64_t>(
			asks, static_cast<uint64_t>(layout.N) + static_cast<uint64_t>(group_config.max_requesters));
		return KeptAskTable::max_memory_bytes(asks) + asks * tree_entry_bytes<ValueName> +
			askers * tree_entry_bytes<decltype(names_by_asker_)::value_type>;
	}

private:
	void erase_name(const ValueName &name, int32_t asker);  // from names_by_asker_

	const LocalValues &local_values_;
	KeptAskTable asks_;
	std::map<int32_t, std::set<ValueName>> names_by_asker_;  // the names of the same asks
};

// For a requester, which asks for its tokens (Requester::set_producer_forecast): whether the node will produce this
// token, by its record.
bool will_produce_token(const Graph &graph, int32_t node, const PeerRecord &peer, const ValueName &token);

}  // namespace protocol
