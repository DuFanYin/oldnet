// The fetching side of a node: what each local place lacks (missing_values.h), which node is asked for it, and the
// pieces that arrive, until the whole value is in its local place. At each reconcile it returns the asks for the node
// to send.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/change_list.h"
#include "protocol/base/env.h"
#include "protocol/exchange/catch_up.h"
#include "protocol/exchange/fetch_table.h"
#include "protocol/exchange/fetch_target.h"
#include "protocol/exchange/holders.h"
#include "protocol/exchange/hooks.h"
#include "protocol/exchange/local_values.h"
#include "protocol/exchange/missing_values.h"
#include "protocol/io/storage.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/membership/vacant_shards.h"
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
	// By node: one refresh in place of the asks it names (pack_asks). Each node here must also be in `all`.
	std::map<int32_t, FetchHook::CombinedRefresh> refreshes;
	void add(int32_t node, const Ask &ask) { all.push_back(OutgoingAsk{ .node = node, .ask = ask }); }
	void add_probe(int32_t node) { all.push_back(OutgoingAsk{ .node = node }); }
};

// Packs the asks into datagrams, for each node in the order given. start_datagram(node): returns a datagram to the node
// with its header filled in, which must leave room for a refresh and an ask. send(node, datagram): sends it. A full
// datagram is sent at once, and the last one for each node at the end, by ascending node id.
//
// A refresh goes into the first datagram for its node and replaces the asks it names, so the node checks it before any
// ask changes what it keeps (Provider::answer_asks). Asks with only_if_held or is_for_lost_bytes stay, because they say
// something the refresh does not.
template <class StartDatagram, class Send> void pack_asks(OutgoingAsks &&asks, StartDatagram start_datagram, Send send)
{
	std::map<int32_t, Datagram> last_datagrams;  // by node, not sent yet
	for (const OutgoingAsks::OutgoingAsk &outgoing : asks.all) {
		const auto refresh = asks.refreshes.find(outgoing.node);
		const bool has_refresh = refresh != asks.refreshes.end();
		const auto [entry, is_new] = last_datagrams.try_emplace(outgoing.node);
		Datagram &datagram = entry->second;
		if (is_new) {
			datagram = start_datagram(outgoing.node);
			datagram.wants_answer = true;
			if (has_refresh)
				datagram.kept_ask_refresh = refresh->second.refresh;
		}
		if (!outgoing.ask)
			continue;
		const Ask &ask = *outgoing.ask;
		const bool says_more = ask.only_if_held || ask.is_for_lost_bytes;
		if (has_refresh && !says_more && refresh->second.names.contains(ask.name))
			continue;
		if (datagram_bytes(datagram) + ask_bytes > max_datagram_bytes) {
			// Sent before start_datagram() is called again: the next header goes on from what this one
			// said.
			send(outgoing.node, std::move(datagram));
			datagram = start_datagram(outgoing.node);
			datagram.wants_answer = true;
		}
		datagram.asks.push_back(ask);
	}
	for (auto &[node, datagram] : last_datagrams)
		send(node, std::move(datagram));
}

class Fetcher {
public:
	struct PieceResult {
		bool is_used = false;
		bool needs_reconcile = false;
	};

	Fetcher(const Env &env, const Verifier &verify, const PeerRecords &peer_records, const Placement &placement,
		const Liveness &liveness, StoredObjects &stored_objects, const HostedShard &hosted_shard,
		NodeStorage &storage, RequestHeaders &headers, Logs &logs, Lane &lane);
	void attach(FetchHook *hook) { hook_ = hook; }
	// The lane's run was replaced or ended: everything about its fetches is dropped. on_demand_values: what the run
	// that takes its place produces for other nodes (nullptr: there is no run).
	void on_run_changed(const OnDemandValues *on_demand_values);
	// Updates what is missing and returns the asks that are due: for what the node pulls into its storage, then
	// the run, then the headers. changes: what changed since the last call. shard_peers: the other nodes on this
	// node's shard. more_for_storage: what it pulls into its storage behind the weights and tables, in this order;
	// one that only adds a copy is not begun while the node lacks something more urgent or weights are to be
	// fetched.
	OutgoingAsks prepare_asks(const ChangeList &changes, const ShardPeers &shard_peers,
		const MoreForStorage &more_for_storage, Time now);
	// Whether the node lacks what an extra copy must wait for: a log that is not whole, or a pull that something
	// waits for. Not one whose values were found nowhere: they may never come.
	bool lacks_more_urgent(const MoreForStorage &more_for_storage) const;
	// A piece arrived from this node in this incarnation. It goes to every local place that accepts the name and is
	// fetching it. is_used: at least one of them took it. needs_reconcile: the node must reconcile, because the
	// value is complete, more of it is due at once, or a loss deadline has passed.
	PieceResult take_piece(const Piece &piece, int32_t sender, const Incarnation &incarnation, Time now);
	// The endpoint, a node or a requester, said how much of a request it has. What the headers lack of it can be
	// asked from there.
	void record_report(int32_t endpoint, const RequestReport &report)
	{
		header_sources_.record_report(request_headers_, endpoint, report);
	}
	// Each answer goes to the local places that accept its name.
	void record_answers(const Datagram &datagram);
	const Holders &holders() const { return holders_; }
	const CatchUp &catch_up() const { return catch_up_; }
	// Whether this value is being fetched with a provider slot (needs_slot).
	bool is_fetched_with_slot(const ValueName &name) const;
	// nullptr: there is no run
	template <class Self> auto *find_table(this Self &self, LocalPlace local_place)
	{
		switch (local_place) {
		case LocalPlace::stored_objects:
			return &self.stored_objects_table_;
		case LocalPlace::logs:
			return &self.headers_table_;
		case LocalPlace::run:
			return self.run_fetch_ ? &self.run_fetch_->table : nullptr;
		}
		std::unreachable();
	}
	const ProviderSlots &slots() const { return slots_; }  // for tests: no message says how many are taken
	FetchTable::DuplicateCounts duplicate_counts() const;  // over all local places and all runs so far
	// The bytes of the values arriving in pieces, over all local places.
	uint64_t memory_bytes() const;
	// How many values are being fetched over all local places, and the most there can be (missing_values.h).
	// more_for_storage_names: the most that prepare_asks is given in more_for_storage.
	size_t asked_name_count() const;
	static uint64_t max_asked_names(
		const Layout &layout, const GroupConfig &group_config, int tokens, uint64_t more_for_storage_names)
	{
		return max_weights_names(group_config) + more_for_storage_names + max_request_names(group_config) +
			max_run_names(layout, group_config, tokens);
	}
	// Memory budget: the fetches of that many values, and the pieces of the requests arriving, one from each
	// requester. The pieces of run values and of weights are in the budgets of the run and of the weights.
	static uint64_t max_memory_bytes(
		const Layout &layout, const GroupConfig &group_config, int tokens, uint64_t more_for_storage_names);
	// As text: what this local place is fetching, and from whom (empty: nothing).
	std::string describe_waiting(LocalPlace local_place, Time now) const;

private:
	// What is fetched for the lane's run. on_demand_values: what the run produces for other nodes. key: what
	// `inputs` was last laid out from.
	struct RunFetch {
		RunFetch(ProviderSlots *slots, const OnDemandValues &on_demand_values_of_run)
			: table(slots),
			  on_demand_values(on_demand_values_of_run)
		{
		}
		FetchTable table;
		const OnDemandValues &on_demand_values;
		RunInputTable inputs;
		CacheKey<MissingValuesKey> key;
	};

	// How long after an ask a value still missing is asked for again. A node whose core is behind has not read yet
	// what came since: were that taken for lost, it would ask for it once more, and be further behind.
	Duration retry_interval() const { return env_.retry_interval() + peer_records_.reading_lag(); }
	// Updates the run's FetchTable. weights_slot_count: WeightsToFetch::slot_count.
	void update_run_missing(OutgoingAsks &out, const ChangeList &changes, int weights_slot_count, Time now);
	// Shortens the suspension of the fetches that these stored values make due sooner (FetchHook::on_value_put).
	void limit_suspensions_for(const std::vector<ValueName> &run_value_puts, Time now);

	// Asks for every value of this local place that is due. changed_nodes: ChangeList::changed_nodes.
	void ask_due_values(
		OutgoingAsks &out, LocalPlace local_place, const std::vector<int32_t> &changed_nodes, Time now);
	// One attempt to fetch a value that is due, and where the asks it makes go.
	struct Attempt {
		OutgoingAsks &out;
		LocalPlace local_place;
		FetchTable &fetch_table;  // of this local place
		FetchState &fetch;
		const MissingValue &missing_value;
		Time now;
	};
	// Makes the attempt. A holder is asked every time. A producer that keeps the ask is asked again only if the
	// hook says so or there is something new to tell it.
	void ask_value(const Attempt &attempt);
	// Probes the nodes besides the one asked (no_node: nobody is asked) that this value may be asked of later.
	void probe_other_nodes(const Attempt &attempt, int32_t asked_node) const;
	// The producer keeps the ask, and there is nothing new to tell it: only the extra nodes are asked, for the
	// value's first window. The fetch is suspended for as long as the hook says, at most one refresh interval.
	void wait_for_producer(const Attempt &attempt, const FetchTarget &target);
	// Sends the node asked the asks for the missing pieces of the window, and to a producer also those to repeat
	// with them (FetchHook::take_asks_to_repeat). Then asks the extra nodes for the same window.
	void send_asks(const Attempt &attempt, const FetchTarget &target, const FetchState::LostPieces &lost,
		bool says_something_new);
	// Asks each of these nodes but excluded_node whether it is there, if that is due (Holders::should_probe).
	void probe_nodes(OutgoingAsks &out, const std::vector<int32_t> &nodes, int32_t excluded_node, Time now) const;
	// The node to ask: a holder (choose_provider), which a value that is due soon does not take; else nobody, for
	// a sum that this node adds up while all its partial sums are on their way; else the producer the hook chooses,
	// unless the value needs a slot or a holder had no place for the ask (FetchState::has_full_holder); else, for
	// an input of the head's partial sum, the node that asked for that partial sum, while it can be asked; else
	// the next candidate of the round. If the value is asked only from its likely holder, none but the first
	// applies.
	FetchTarget choose_target(const Attempt &attempt) const;
	// The same, and stores how far the round came. A finished round starts again once a retry interval has passed
	// since a node was last asked.
	FetchTarget take_target(const Attempt &attempt);
	// The node asked is not known to hold the value, so one more node may be asked for this window of it
	// (FetchHook::find_extra_search), with only_if_held set: it neither keeps the ask nor produces the value. It
	// is one whose record shows it to hold the value, else the next of the round, and a finished round starts
	// again: while an ask is kept nothing else moves the round on, and the nodes it skips wait for its end.
	void ask_extra_nodes(const Attempt &attempt, uint32_t window_offset, uint32_t window_length);

	// For one local place that accepts the name.
	PieceResult take_piece_for(
		LocalPlace local_place, const Piece &piece, int32_t sender, const Incarnation &incarnation, Time now);
	// Gives a complete value to its local place.
	void put_value(LocalPlace local_place, const ValueName &name, FetchTable::PieceResult &&piece_result);

	const Env &env_;
	const Verifier &verify_;
	const PeerRecords &peer_records_;
	StoredObjects &stored_objects_;  // takes complete ranges
	const HostedShard &hosted_shard_;
	NodeStorage &storage_;
	RequestHeaders &request_headers_;  // takes requests and tokens
	Logs &logs_;                       // take the partial sums pulled with a snapshot
	Lane &lane_;                       // takes the run's values
	// nullptr: a value without a known holder is asked from one candidate after another.
	FetchHook *hook_ = nullptr;

	// ---- its own state
	// Shared by all local places. It outlives the run and a move to another shard: what was asked for before may
	// still arrive.
	ProviderSlots slots_{ env_.max_providers() };
	Holders holders_;
	CatchUp catch_up_;
	// What the node pulls into its storage with no step waiting: ranges of weights, of tables and of a snapshot,
	// and the partial sums that the snapshot is kept with.
	FetchTable stored_objects_table_{ &slots_ };
	FetchTable headers_table_{ &slots_ };  // requests and tokens
	HeaderSources header_sources_;
	std::optional<RunFetch> run_fetch_;                     // nullopt: there is no run
	FetchTable::DuplicateCounts earlier_duplicate_counts_;  // of earlier runs
};

}  // namespace protocol
