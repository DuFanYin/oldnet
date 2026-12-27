// The fetching side of a node. At each reconcile it updates what each local store lacks (missing_values.h), chooses a
// node for every missing value that is due, and returns the asks for the node to send. It assembles the pieces that
// arrive and stores each complete value.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/exchange/fetch_table.h"
#include "protocol/exchange/fetch_target.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/hooks.h"
#include "protocol/exchange/local_values.h"
#include "protocol/exchange/missing_values.h"
#include "protocol/io/storage.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/on_demand_values.h"
#include "protocol/serving/request_headers.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// What the node is to send about its missing values, in this order.
struct OutgoingAsks {
	struct OutgoingAsk {
		int32_t node = no_node;
		std::optional<Ask> ask = {};  // none: a probe, a header alone that asks whether the node is there
	};
	std::vector<OutgoingAsk> all;
	// By node: one refresh in place of the asks it names, except those already sent. Each node here must also be in
	// `all`.
	std::map<int32_t, FetchHook::CombinedRefresh> refreshes;
	void add(int32_t node, const Ask &ask) { all.push_back(OutgoingAsk{ .node = node, .ask = ask }); }
	void add_probe(int32_t node) { all.push_back(OutgoingAsk{ .node = node }); }
};

// Packs the asks into datagrams, for each node in the order given. start_datagram(node): a new datagram with this
// node's header. send(node, datagram): sends it. A full datagram is sent at once. The last one for each node is sent at
// the end, by ascending node id.
//
// A refresh goes into the last datagram for its node and replaces the asks it names there. Asks with only_if_held or
// is_for_lost_bytes stay, because they say something the refresh does not.
template <class StartDatagram, class Send> void pack_asks(OutgoingAsks &&asks, StartDatagram start_datagram, Send send)
{
	std::map<int32_t, Datagram> last_datagrams;  // by node, not sent yet
	for (const OutgoingAsks::OutgoingAsk &outgoing : asks.all) {
		const auto [entry, is_new] = last_datagrams.try_emplace(outgoing.node);
		Datagram &datagram = entry->second;
		const bool is_full = !is_new && datagram_bytes(datagram) + ask_bytes > max_datagram_bytes;
		// Sent before start_datagram() is called again: the next header continues from what this one said.
		if (is_full)
			send(outgoing.node, std::move(datagram));
		if (is_new || is_full) {
			datagram = start_datagram(outgoing.node);
			datagram.wants_answer = true;
		}
		if (outgoing.ask)
			datagram.asks.push_back(*outgoing.ask);
	}
	for (const auto &[node, combined] : asks.refreshes) {
		Datagram &datagram = last_datagrams.at(node);
		std::erase_if(datagram.asks, [&](const Ask &ask) {
			return !ask.only_if_held && !ask.is_for_lost_bytes && combined.names.count(ask.name) > 0;
		});
		datagram.kept_ask_refresh = combined.refresh;
	}
	for (auto &[node, datagram] : last_datagrams)
		send(node, std::move(datagram));
}

class Fetcher {
public:
	struct PieceResult {
		bool is_accepted = false;
		bool needs_reconcile = false;
	};

	Fetcher(const Env &env, const Verifier &verify, const PeerRecords &peer_records, const Placement &placement,
		HostedShard &hosted_shard, NodeStorage &storage, RequestHeaders &headers, Lane &lane,
		ChangeList &changes);
	void attach(FetchHook *hook) { hook_ = hook; }
	// The lane's run was replaced or ended: everything about the old run's fetches is dropped. on_demand_values:
	// what the new run makes for other nodes (nullptr: there is no run).
	void on_run_changed(const OnDemandValues *on_demand_values);
	// Updates what is missing and returns the asks that are due: for the weights, then the run, then the headers.
	// changes: what changed since the last call. should_pull_first_copy: this node is the one to pull the first
	// copy of its shard's weights (ShardPeers::should_pull_first_copy).
	OutgoingAsks make_asks(const ChangeList &changes, bool should_pull_first_copy, uint64_t now);
	// A piece arrived from this node in this incarnation. It goes to every local store that accepts the name and is
	// fetching it. is_accepted: at least one of them took it. needs_reconcile: the node is to go over its state now
	// (Node::reconcile), because the value is complete, more of it is to be asked for at once, or a loss deadline
	// has passed. Any other piece changes nothing the node decides by.
	PieceResult take_piece(const Piece &piece, int32_t sender, const Incarnation &incarnation, uint64_t now);
	// The endpoint, a node or a requester, said how much of a request it has. What the headers lack of it can be
	// asked from there.
	void record_report(int32_t endpoint, const RequestReport &report)
	{
		header_sources_.record_report(request_headers_, endpoint, report);
	}
	// Each answer goes to the local stores that accept its name.
	void record_answers(const Datagram &datagram);
	const Holders &holders() const { return holders_; }
	// Whether this value is being fetched with a provider slot (needs_slot).
	bool is_fetched_with_slot(const ValueName &name) const;
	const FetchTable *find_table(LocalStore store) const;  // nullptr: there is no run
	const ProviderSlots &slots() const { return slots_; }
	FetchTable::DuplicateCounts duplicate_counts() const;  // over all local stores and all runs so far
	// The bytes of the values arriving in pieces.
	uint64_t memory_bytes() const;
	// How many values are being fetched now over all local stores, and the most there can be (missing_values.h).
	size_t asked_name_count() const;
	static uint64_t max_asked_names(const Layout &layout, const GroupConfig &group_config, int tokens)
	{
		return max_weights_names(group_config) + max_request_names(group_config) +
			max_run_names(layout, group_config, tokens);
	}
	// Memory budget: the fetches of that many values, and the pieces of the requests arriving, one from each
	// requester. The pieces of run values and of weights are in the budgets of the run and of the weights.
	static uint64_t max_memory_bytes(const Layout &layout, const GroupConfig &group_config, int tokens);
	// For logs: what this local store is fetching, and from whom (empty: nothing).
	std::string describe_waiting(LocalStore store, uint64_t now) const;

private:
	// What is fetched for the lane's run. key: what `inputs` was last laid out from.
	struct RunFetch {
		RunFetch(ProviderSlots *slots, std::vector<ValueName> *arriving_changed)
			: table(slots, arriving_changed)
		{
		}
		FetchTable table;
		RunInputTable inputs;
		CacheKey<MissingValuesKey> key;
	};

	FetchTable *find_table(LocalStore store)
	{
		return const_cast<FetchTable *>(std::as_const(*this).find_table(store));
	}
	// Updates the run's FetchTable. weights_slot_count: the slots the weights take (WeightsToFetch::slot_count).
	void update_run_missing(const ChangeList &changes, int weights_slot_count, uint64_t now);
	// Shortens the suspension of the fetches that these new values make due sooner (FetchHook::on_value_stored).
	void limit_suspensions_for(const std::vector<ValueName> &run_value_puts, uint64_t now);

	// Asks for every value of this local store that is due. changed_nodes: the nodes whose records changed since
	// the last call.
	void ask_due_values(
		OutgoingAsks &out, LocalStore store, const std::vector<int32_t> &changed_nodes, uint64_t now);
	// One attempt to fetch a value that is due. A holder is asked every time. A node the ask is left with is asked
	// again only if the hook says so or there is something new to tell it.
	void ask_value(OutgoingAsks &out, LocalStore store, FetchState &fetch, uint64_t now);
	// Probes the nodes besides the one asked (no_node: nobody is asked) that this value may be asked of later.
	void probe_other_nodes(OutgoingAsks &out, const MissingValue &missing_value, const FetchState &fetch,
		int32_t asked_node, uint64_t now) const;
	// The producer keeps the ask, and there is nothing new to tell it: only the extra nodes are asked, for the
	// value's first window. The fetch is suspended for as long as the hook says.
	void wait_for_producer(
		OutgoingAsks &out, LocalStore store, FetchState &fetch, const FetchTarget &target, uint64_t now);
	// Sends the node the asks for the missing pieces of the window, and to a producer the asks to repeat with them
	// (FetchHook::take_asks_to_repeat). Then asks the extra nodes for the same window.
	void send_asks(OutgoingAsks &out, LocalStore store, FetchState &fetch, const FetchTarget &target,
		const FetchState::LostPieces &lost, bool says_something_new, uint64_t now);
	// Asks each of these nodes for an answer if it is unresponsive and that is due (Holders::should_probe).
	void probe_nodes(
		OutgoingAsks &out, const std::vector<int32_t> &nodes, int32_t excluded_node, uint64_t now) const;
	// Which node to ask: a holder; else the producer the hook chooses (not for a value that needs a slot); else the
	// next candidate of the round, which may hold the value although its record does not say so.
	FetchTarget choose_target(LocalStore store, const FetchState &fetch, uint64_t now) const;
	// The same, and stores how far the round came. A finished round starts again once a retry interval has passed
	// since a node was last asked.
	FetchTarget take_target(LocalStore store, FetchState &fetch, uint64_t now);
	// The node asked is not known to hold the value, so others may be asked as well
	// (FetchHook::choose_extra_search): the counterpart and the nodes of this shard, and the next candidate of the
	// round. extra_ask: the ask to send. It has only_if_held set, so that none of them keeps the ask or produces
	// the value.
	void ask_extra_nodes(
		OutgoingAsks &out, LocalStore store, FetchState &fetch, const Ask &extra_ask, uint64_t now);

	// For one local store that accepts the name.
	PieceResult take_piece_for(
		LocalStore store, const Piece &piece, int32_t sender, const Incarnation &incarnation, uint64_t now);
	// Puts a complete value where its name says.
	void store_value(LocalStore store, const ValueName &name, std::vector<char> &&bytes);

	const Env &env_;
	const Verifier &verify_;
	const PeerRecords &peer_records_;
	const Placement &placement_;
	HostedShard &hosted_shard_;  // takes complete ranges
	NodeStorage &storage_;
	RequestHeaders &request_headers_;  // takes requests and tokens
	Lane &lane_;                       // takes the run's values
	// The run's FetchTable adds the values whose pieces start or stop arriving.
	ChangeList &changes_;
	const OnDemandValues *on_demand_values_ = nullptr;  // nullptr: there is no run
	// nullptr: a value without a known holder is asked from one candidate after another.
	FetchHook *hook_ = nullptr;

	// ---- its own state
	Holders holders_;
	// Shared by all local stores. It outlives the run and a move to another shard: what was asked for before may
	// still arrive.
	ProviderSlots slots_{ env_.max_providers() };
	FetchTable weights_table_{ &slots_ };  // weights and tables
	FetchTable headers_table_{ &slots_ };  // requests and tokens
	HeaderSources header_sources_;
	std::optional<RunFetch> run_fetch_;                     // nullopt: there is no run
	FetchTable::DuplicateCounts earlier_duplicate_counts_;  // of earlier runs
};

}  // namespace protocol
