// Kept asks (OptimizationSwitches::kept_asks). A value that no node holds yet is asked of the node that will produce
// it. That node keeps the ask and sends the value the moment it has it.
//
// That a node will produce a value is a forecast, so it decides only where an ask waits. A node that holds the value is
// always asked first, and while an ask waits, the asker goes on looking for other holders.
#pragma once
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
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
// it says something new, or after a refresh interval. The asks kept by one node are repeated together, and then one
// message may replace them (KeptAskRefresh).
class KeptAskFetcher : public FetchHook {
public:
	// fetcher: the one whose asks these are.
	KeptAskFetcher(const Env &env, const PeerRecords &peer_records, const Lane &lane,
		const HostedShard &hosted_shard, const RequestHeaders &headers, const Fetcher &fetcher);
	// Memory budget (max_memory_bytes), for so many names asked for (Fetcher::max_asked_names). Per name: 120 bytes
	// for its state with the map entry, and 56 for an entry in unconfirmed_digests_. Per stage: one step.
	static constexpr uint64_t bytes_per_name = 176;
	static uint64_t max_memory_bytes(const Layout &layout, uint64_t names)
	{
		return names * bytes_per_name + (uint64_t)layout.G * sizeof(int32_t);
	}
	ProducerChoice choose_producer(
		LocalStore store, const MissingValue &missing_value, const FetchState &fetch, uint64_t now) override;
	ExtraSearch choose_extra_search(
		LocalStore store, const MissingValue &missing_value, const FetchState &fetch, uint64_t now) override;
	std::vector<Ask> take_asks_to_repeat(LocalStore store, const MissingValue &missing_value,
		const FetchState &fetch, bool says_something_new, uint64_t now) override;
	std::map<int32_t, CombinedRefresh> take_refreshes() override;
	void on_answer(LocalStore store, const Answer &answer, const AnswerSource &source) override;
	void on_answer(const KeptAskRefresh::Answer &answer, const AnswerSource &source) override;
	std::vector<Deadline> on_piece(LocalStore store, const ValueName &name, const FetchTable::PieceResult &result,
		int32_t sender, uint64_t now) override;
	std::vector<Deadline> on_value_stored(const ValueName &name, uint64_t now) override;
	void on_nodes_changed(const std::vector<int32_t> &nodes) override;
	void on_fetch_ended(LocalStore store, const ValueName &name) override;
	void on_run_changed() override;

private:
	// What is known of one ask besides its FetchState.
	struct KeptAskState {
		// The last answer in which a node said that it keeps the ask. echo is 0 if none did, or if a piece of
		// the value came since. It counts only while the ask is with that node (find_fetch_kept_by).
		AnswerSource kept_answer;
		// The value is late from this time on, because one produced at the same point of the step has come (0:
		// none has).
		uint64_t late_at = 0;
		// When other holders were last looked for: the likely ones, and the next candidate of the round.
		uint64_t searched_likely_at = 0;
		uint64_t searched_next_at = 0;

		// Until when the ask need not be repeated: answer_lifetime after kept_answer, but not once the value is
		// late.
		uint64_t suspended_until(uint64_t answer_lifetime) const;
	};
	// What a node is to a value it does not hold. not_producer: it will not produce it. unconfirmed: it stands in
	// for a failed counterpart and has not answered yet (Holders::is_stand_in). later, soon: it will produce it.
	// The order matters: a greater rank is preferred.
	enum class ProducerRank : uint8_t { not_producer, unconfirmed, later, soon };
	struct RankedProducer {
		int32_t node = no_node;
		ProducerRank rank = ProducerRank::not_producer;
	};

	// By the node's record (Graph::will_produce).
	ProducerRank rank_by_record(int32_t node, const ValueName &name, uint64_t now) const;
	// The rank of a node that has not answered this node.
	ProducerRank rank_of_silent_node(
		int32_t node, const MissingValue &missing_value, const FetchState &fetch, uint64_t now) const;
	ProducerRank rank_to_leave_ask_with(
		int32_t node, const MissingValue &missing_value, const FetchState &fetch, uint64_t now) const;
	// The node to leave the ask with (its node is no_node: none).
	RankedProducer find_producer(const MissingValue &missing_value, const FetchState &fetch, uint64_t now) const;
	bool is_producer_behind(const MissingValue &missing_value, const FetchState &fetch, uint64_t now) const;
	int32_t last_produced_step(int stage) const;
	void record_produced(int32_t shard, int32_t step);  // a node on this shard computed this step
	static bool is_ask_kept_by(int32_t node, const KeptAskState &kept_ask, const FetchState &fetch);
	// The ask, if the node keeps it (nullptr otherwise).
	const FetchState *find_fetch_kept_by(int32_t node, LocalStore store, const ValueName &name) const;
	// The names of all asks this node keeps. nullopt: one message cannot replace them, because one has something
	// new to say, or was kept in another incarnation of the node.
	std::optional<std::set<ValueName>> names_to_refresh(int32_t node) const;

	const Env &env_;
	const PeerRecords &peer_records_;
	const Lane &lane_;
	const HostedShard &hosted_shard_;
	const RequestHeaders &request_headers_;
	const Fetcher &fetcher_;

	// By LocalStore, then by name asked for.
	std::array<std::map<ValueName, KeptAskState>, local_store_count> states_;
	// By stage: the farthest step known to be computed there, over all that nodes said during the run. A node whose
	// KV cache includes a step proves the step for its own stage and for every earlier one. This never goes back: a
	// step once computed stays so, whatever becomes of the node. An earlier stage is never behind a later one.
	std::vector<int32_t> produced_through_;
	// The nodes that were sent a refresh and have not confirmed it, each with the digest sent.
	std::map<int32_t, uint32_t> unconfirmed_digests_;
	// Since the last take_refreshes: the nodes whose kept asks were repeated because their refresh interval was
	// over, and the nodes that were sent an ask that says something new.
	std::set<int32_t> refreshed_nodes_;
	std::set<int32_t> nodes_told_something_new_;
};

// The providing side: the asks others left here for what the lane's run will produce. They have a quota of their own.
// Such asks come step after step without end, and in a shared quota they would keep out the asks for what the node has.
// An ask beyond the quota is not kept, and the answer does not say that it is.
class KeptAskProvider : public ProvideHook {
public:
	KeptAskProvider(const Env &env, const Verifier &verify, const LocalValues &local_values);
	bool try_keep(const Ask &ask, int32_t asker, const NodeRecord &node_record, uint64_t now) override;
	void drop_ask(const ValueName &name, int32_t asker) override;
	RefreshResult check_refresh(const KeptAskRefresh &refresh, int32_t asker) const override;
	std::vector<KeptAskTable::FinishedAsk> take_finished(
		const std::vector<ValueName> &held_changed, const NodeRecord &node_record, uint64_t now) override;
	void drop_step_asks(int32_t asker, const RequestId &request) override;
	void on_run_changed() override;

	const KeptAskTable &kept_asks() const { return asks_; }
	// The asks `asker` left here, as one refresh.
	KeptAskRefresh expected_refresh_from(int32_t asker) const;

	// As many asks as this node gets if it is the only one left on its shard. Then every node of a shard that takes
	// its values has it as counterpart: as many as a shard has nodes, at least two. The other shards of its stage
	// ask for its partial sum and its slice of the sum, for each all-reduce of two steps. The next stage's shards
	// ask for its stage output and its partial sum of the handoff, for the step they compute and the
	// fetch_ahead_steps after it.
	static size_t max_count(const Layout &layout, const GroupConfig &group_config);
	// Memory budget (max_memory_bytes): each ask, and its name once more in names_by_asker_.
	static uint64_t max_memory_bytes(const Layout &layout, const GroupConfig &group_config)
	{
		const size_t asks = max_count(layout, group_config);
		return KeptAskTable::max_memory_bytes(asks) + asks * bytes_per_name;
	}

private:
	static constexpr uint64_t bytes_per_name = 64;

	void erase_name(const ValueName &name, int32_t asker);  // from names_by_asker_

	const LocalValues &local_values_;
	KeptAskTable asks_;
	std::map<int32_t, std::set<ValueName>> names_by_asker_;  // the names of the same asks
};

// For a requester, which asks for its tokens (Requester::set_producer_forecast): whether the node will produce this
// token, by its record `peer`, so that the ask can be left with it.
bool will_produce_token(const Graph &graph, int32_t node, const PeerRecord &peer, const ValueName &token);

}  // namespace protocol
