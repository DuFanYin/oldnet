// A node (spec/decisions/): one loop that reconciles. Each input goes to the units that keep what it says. Then the
// node does what its state allows and asks for what it still lacks (Node::reconcile).
#pragma once
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/fetcher.h"
#include "protocol/exchange/local_values.h"
#include "protocol/exchange/provider.h"
#include "protocol/io/compute.h"
#include "protocol/io/network.h"
#include "protocol/io/storage.h"
#include "protocol/membership/membership.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/vacant_shards.h"
#include "protocol/node/state.h"
#include "protocol/optimize/kept_asks.h"
#include "protocol/optimize/snapshots.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/log.h"
#include "protocol/serving/on_demand_values.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/request_reporter.h"
#include "protocol/serving/run_values.h"
#include "protocol/transport/datagram.h"
#include "protocol/transport/uplink.h"

namespace protocol {

// ---- what drives a node (Node::input)
// There are four kinds of input, each with the device's time: a datagram arrived (DatagramInput), a wakeup
// (WakeupInput), an answer of the compute side (ComputeAnswer), an answer of the storage (StorageAnswer).
//
// tick: comes at least every Node::tick_interval. link: the uplink can be given more (Node::next_link_wakeup_at).
enum class WakeupInput : uint8_t { tick, link };

// A node keeps no sessions. What it does next follows from its state alone, so a datagram may be lost, repeated or
// late: the node asks again for what is still missing.
//
// Its state is nested by lifetime. When an outer part is replaced, the inner parts are made anew, not emptied piece by
// piece:
// - the process: its shard and the loaded weights, what it heard of the others, the request headers and the logs;
// - the run of one request in the lane: its values, and what is asked for and provided for it. It ends when another
//   request is to be computed (RequestHeaders::choose_request) or when the request is over;
// - the KV cache, and the step computed from it.
//
// The compute side's answers carry the load epoch, the run, the KV cache version and the step they were asked in
// (Ticket). The node ignores an answer whose ticket has lapsed (current_run), so it may drop a KV cache at any time,
// even in the middle of a step.
//
// No node decides for another: each chooses its shard and its request from what it heard itself. Whether it moves to
// another shard does not depend on its lane (decide_move). Its storage serves other nodes, whatever the node computes.
class Node {
public:
	// What the node did, counted. NODE_COUNTS names each count once, and each() calls f with every name and count.
	//
	// steps_blocked_by_storage: steps that waited for the storage alone (max_unwritten_steps). moves: how often it
	// left its shard for another. pieces_unused: pieces that were not asked for or already here. The next four:
	// what it cost to ask one node after another for a value (FetchTable::DuplicateCounts). optimization_words:
	// what only an optimization says, parities included; 0 with none on. kept_ask_words and parity_words: the part
	// of it that is the kept asks' and the parities. An ask for lost bytes is in neither. The last three: the bytes
	// of the values' pieces it sent, by what the asker said the ask was for (Priority).
	// clang-format off
#define NODE_COUNTS(X) \
	X(steps_blocked_by_storage) X(moves) X(datagrams_in) X(datagrams_out) X(bytes_out) X(pieces_in) X(pieces_unused) \
	X(provider_switches) X(pieces_left_in_flight) X(duplicate_pieces_after_switch) X(duplicate_pieces_from_search) X(optimization_words) X(kept_ask_words) X(parity_words) \
	X(step_piece_bytes_out) X(background_piece_bytes_out) X(extra_copy_piece_bytes_out)
	// clang-format on
	struct Counts {
#define X(n) uint64_t n = 0;
		NODE_COUNTS(X)
#undef X
		Counts &operator+=(const Counts &other)
		{
#define X(n) n += other.n;
			NODE_COUNTS(X)
#undef X
			return *this;
		}
		template <class F> void each(F &&f) const
		{
#define X(n) f(#n, n);
			NODE_COUNTS(X)
#undef X
		}
	};

	// layout, model: the group's layout and the model's shape on it. The layout must outlive the node.
	Node(const Layout &layout, const ModelShape &model, const Settings &settings, int32_t id, NodeNetwork &network,
		ComputeSide &compute, NodeStorage &storage);
	Node(const Node &) = delete;
	Node &operator=(const Node &) = delete;
	const Env env;  // what stays the same as long as the node lives

	// ---- what drives it; each call comes with the device's time
	// Starts the process, from what its storage holds. incarnation: its number comes from the storage, one more
	// than the last, and its nonce tells it from every other process of the node. stored_shards, stored_tables: the
	// shards whose weights and the stages whose tables the storage holds.
	void start(Time now, Incarnation incarnation, const std::set<int32_t> &stored_shards,
		const std::set<int32_t> &stored_tables);
	void input(Time now, DatagramInput &&datagram);
	void input(Time now, WakeupInput wakeup);
	void input(Time now, ComputeAnswer &&answer);
	void input(Time now, StorageAnswer &&answer);
	Duration tick_interval() const { return env.timing.tick_interval; }
	// When the node should be given WakeupInput::link (nullopt: its next tick is soon enough). The call may come up
	// to Timing::max_wakeup_delay late (Uplink::next_wakeup_at). It only sends queued pieces and starts the storage
	// reads they make room for.
	std::optional<Time> next_link_wakeup_at() const { return uplink_.next_wakeup_at(); }

	// ---- what it is, for whoever watches it
	NodeState state() const;
	// what it says of itself, as of its last reconcile
	const NodeRecord &node_record() const { return node_record_; }
	// the shard it is on now, also in the middle of an input
	int32_t current_shard() const { return hosted_shard_.current_shard(); }
	// the node on whose word it left its last shard (no_node: it has left none)
	int32_t move_confirmed_by() const { return move_confirmed_by_; }
	Counts counts() const;
	// what it waits for, on one line: its KV cache and step, what it asks for and whom it asked
	std::string describe_waiting() const;
	// Whether an ask of this priority would get the value from it (LocalValues::can_give).
	bool can_give(const ValueName &name, Priority priority) const { return local_values_.can_give(name, priority); }
	// Whether something of the value is yet to leave for `asker` (Uplink::owes).
	bool owes(int32_t asker, const ValueName &name) const { return uplink_.owes(asker, name); }
	// The bytes of values in memory, by the items of MemoryBudget. The node's tables are in none of them.
	struct HeldBytes {
		// The values that the node itself holds.
		// run_values: those of its own steps, those of them arriving in pieces, and what its logs have not
		// written unless the run holds the same bytes.
		uint64_t run_values = 0;
		uint64_t for_peers = 0;        // what it produced or read for other nodes
		uint64_t request_headers = 0;  // the requests' headers, held and arriving
		// What it pulls into its storage, arriving in pieces: ranges, and the partial sums of a snapshot.
		uint64_t arriving_ranges = 0;
		uint64_t values() const { return run_values + for_peers + request_headers + arriving_ranges; }
		// What it has handed on. unwritten_ranges: what it pulled that its storage has yet to write.
		// uplink_queues: the pieces that wait for the uplink, whose bytes are those of values above or of
		// values dropped since.
		uint64_t unwritten_ranges = 0, uplink_queues = 0;
	};
	HeldBytes held_bytes() const;
	// The most that a node held, over the moments note() was called at: of each item, and of the values at once.
	struct MostHeld {
		HeldBytes of_each;
		uint64_t values_at_once = 0;
		void note(const HeldBytes &held);
		// Calls f with each number's name and bytes, as Counts::each does.
		template <class F> void each(F &&f) const
		{
			f("most_run_values_bytes", of_each.run_values);
			f("most_for_peers_bytes", of_each.for_peers);
			f("most_request_headers_bytes", of_each.request_headers);
			f("most_arriving_ranges_bytes", of_each.arriving_ranges);
			f("most_unwritten_ranges_bytes", of_each.unwritten_ranges);
			f("most_uplink_queues_bytes", of_each.uplink_queues);
			f("most_values_bytes", values_at_once);
		}
	};
	// The bytes of the weights, of the tables and of the snapshots that its storage holds.
	struct StoredBytes {
		uint64_t weights = 0, tables = 0, snapshots = 0;
	};
	StoredBytes stored_bytes() const;
	const Membership &membership() const { return membership_; }
	const RequestHeaders &request_headers() const { return request_headers_; }
	const Logs &logs() const { return logs_; }
	const Lane &lane() const { return lane_; }
	const Fetcher &fetcher() const { return fetcher_; }

private:
	struct OwnEntryKey {  // what its roster entry is computed from
		Incarnation incarnation;
		int32_t shard;
		uint64_t storage_version, logs_version;  // HostedShard::storage_version, Logs::version
		bool operator==(const OwnEntryKey &) const = default;
	};

	// ---- its loop (node.cpp)
	void reconcile();
	// Takes one action, if there is one to take: the process's first, then the lane's. true: it took one.
	bool take_next_action();
	// The table rows of the run's next step, from the node's own storage; whether they were there.
	bool take_own_rows(RequestRun &run);
	// Sets the request its lane computes. true: a run ended or began.
	bool update_request();
	void tick();
	void drop_unneeded_values(RequestRun &run);
	// Leaves for a vacant shard, if this node is the one to go. Called once per gossip interval, and when the word
	// it waits for is heard.
	void move_if_needed();
	void move_to_shard(int32_t shard);

	bool is_alive(int32_t node) const
	{
		return env.layout.is_node(node) && !membership_.liveness().is_failed(node, now_);
	}
	// The run that an answer of the compute side belongs to, by its ticket (nullptr: the answer has lapsed). run:
	// the same weights are loaded and the run is not over. kv_cache: and the run still has that KV cache. step: and
	// it still computes that step.
	enum class AnswerScope : uint8_t { run, kv_cache, step };
	RequestRun *current_run(const Ticket &ticket, AnswerScope scope);
	// What the compute side answered. A sum or a stage output is stored by its name, whatever step is current. A
	// partial sum stops the current step and StepDone ends it, so these two must be of that step. Each returns
	// whether the answer was taken, and the node reconciles for one that was.
	bool take(PartialSumComputed &partial_sum);
	bool take(SumComputed &sum);
	bool take(StageOutputComputed &output);
	bool take(StepDone &done);
	bool take(HeadPartialSumComputed &head);
	bool take(KvCacheLost &lost);
	bool take(ShardLoaded &loaded);
	bool take(SnapshotSaved &saved);
	bool take(KvCacheLoaded &loaded);
	// What the storage answered. Each returns whether the node reconciles for it.
	bool take(RangeRead &read);
	bool take(RangeWritten &written);
	bool take(RowsRead &read);
	bool take(LogRead &read);
	bool take(LogWritten &written);
	bool take(MarkWritten &written);

	// ---- what it hears (messages.cpp)
	void receive_datagram(int32_t sender, std::vector<char> &&bytes);
	// true: a datagram should go back to the sender, for the roster (Roster::record_datagram)
	bool handle_datagram(Datagram &&datagram);
	bool is_awaited_word(const Datagram &datagram) const;
	// What is known of a node (nullptr: it is no node, or was neither heard nor asked), and the request it says it
	// computes.
	const PeerRecord *find_record(int32_t node) const;
	RequestId request_computed_by(int32_t node) const;

	// How far this node has the log of the stage that the endpoint says it is on (NamedLaneRecord).
	std::optional<OtherStageLog> find_log_of_stage_of(int32_t endpoint) const;
	// ---- what it says (messages.cpp)
	// The header of every datagram to this endpoint: the node's records, its echo of that endpoint, the request
	// reports, the roster's digest, and as many of the roster entries the endpoint lacks as keep the header within
	// max_bytes. Only the entries give way: the rest may take more than max_bytes. The caller adds asks and
	// answers.
	Datagram start_datagram(int32_t endpoint, size_t max_bytes);
	// Adds what it says of the requests (RequestReporter::make_reports), by what that endpoint said of them.
	void add_request_reports(int32_t endpoint, Datagram &datagram);
	// Updates its own roster entry: the shard it is on, what its storage holds, and the former shards whose values
	// are still in its logs. Does nothing while these are unchanged (OwnEntryKey).
	void update_own_entry();
	// Stamps the datagram, records what it asks and which roster entries it tells (Membership::stamp_and_record),
	// and sends it. Returns the stamp's time.
	Time send_datagram(int32_t endpoint, Datagram &&datagram);
	void send_piece(int32_t endpoint, const Piece &piece);
	void send_bytes(int32_t endpoint, std::vector<char> &&bytes);
	// How many words of a datagram only an optimization says: a refresh of the kept asks or its answer, an ask for
	// lost bytes, an answer that the ask is kept, and an only_if_held ask for a value that takes no slot (one for a
	// value that takes a slot is asked so without any optimization too).
	uint64_t count_optimization_fields(const Datagram &datagram) const;
	// Asks the node for an answer: what it says of itself comes with it.
	void send_probe(int32_t node);
	// Starts a gossip with the next node in turn, if it is time (Membership::take_gossip_partner). is_new_interval:
	// a gossip interval has begun. Within an interval a gossip starts only if the last partner has not answered.
	void start_gossip(bool is_new_interval);
	// Tells a node how long ago each node was last known alive, in as many datagrams as it takes.
	void send_liveness_ages(int32_t node);
	// Sends each asker a header alone. This node will not have the value it was asked for, and the records in the
	// header say so.
	void tell_value_will_not_come(const std::set<int32_t> &askers);
	// Sends the asks, packed into as few datagrams as they fit in (pack_asks).
	void send_asks(OutgoingAsks &&asks);
	// Answers the asks of a datagram at once (Provider::answer_asks). The values themselves wait for the uplink. A
	// datagram that starts a gossip is answered with the liveness ages instead.
	void answer_asks(const Datagram &datagram);
	// Sends queued pieces as far as the uplink allows (Uplink::send_ready_pieces). Pieces for a failed node or a
	// timed-out requester are dropped.
	void use_free_uplink();

	// ---- what it is connected to
	NodeNetwork &network_;
	ComputeSide &compute_;
	NodeStorage &storage_;
	// What changed since the last reconcile. Whoever changes state records it here, and only reconcile takes it.
	ChangeList changes_;
	const Verifier verifier_;  // recomputes and compares cached results (Settings::verify)

	// ---- the process's
	Membership membership_;
	Uplink uplink_;
	Counts counts_;
	Time now_;
	NodeRecord node_record_;  // what it says of itself, as of its last reconcile
	StoredObjects stored_objects_;
	HostedShard hosted_shard_;
	Logs logs_;
	RequestHeaders request_headers_;
	RequestReporter request_reporter_;

	// ---- its lane (protocol/serving/lane.h) and the two sides of the exchange (protocol/exchange/)
	Lane lane_;
	// what the run produces when others ask for it (none: there is no run)
	std::optional<OnDemandValues> on_demand_values_;
	LocalValues local_values_;
	Provider provider_;
	Fetcher fetcher_;
	// The optimization Optimizations::kept_asks, attached to the two above if it is on: the asks this node
	// keeps for others, and those that others keep for it.
	std::optional<KeptAskProvider> kept_ask_provider_;
	std::optional<KeptAskFetcher> kept_ask_fetcher_;
	Snapshots snapshots_;

	// ---- what it remembers from one reconcile to the next
	CacheKey<OwnEntryKey> own_entry_key_;  // of the entry as last computed
	// when the current refresh interval and gossip interval began
	Time refresh_at_, gossip_at_;
	ShardPeers shard_peers_;  // the other nodes on its shard, as last looked at
	// The vacant shard it is matched to, and since when.
	VacancyMatch vacancy_match_;
	int32_t move_confirmed_by_ = no_node;
};

}  // namespace protocol
