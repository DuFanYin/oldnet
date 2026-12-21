// The protocol: every rule of the distributed system, for one node (docs/protocol.md). Single-threaded and
// deterministic: it does no I/O, reads no clock and computes nothing of the model. Events come in as calls
// (each with the time), effects go out through protocol/io.h's NodeNetwork, ComputeSide and NodeStorage.
//
// Safety rests on two facts alone: a value's name decides its bits, and the compute side takes a step's input only
// on the KV cache before it. Whatever the rules do wrong costs time, never a wrong token.
//
// Node, below, is the loop. Each event it takes is a transition (a request's, by the rules of request/, or the node's
// own: Assign, TakeOver, StepDown, which change where the node is and so every request on it), the reactions that
// follow it (what delivery and pushing do of the change), then the scheduling, which asks its policies by name.
// Its files go by the kind of event: node.cpp (events in, the tick, a request's life), node_records.cpp (records
// and assignments, the coordinator's role), node_values.cpp (values that come and are kept), node_compute.cpp (computing),
// node_kv_cache.cpp (the KV cache chain: checkpoints and KV caches).
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/assignment/assignment.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/delivery/bulk_pulling.h"
#include "protocol/node/delivery/shard_pulling.h"
#include "protocol/node/delivery/table_rows.h"
#include "protocol/node/delivery/checkpoint_copies.h"
#include "protocol/node/request/actions.h"
#include "protocol/node/request/coordinator_role.h"
#include "protocol/node/request/computing.h"
#include "protocol/node/delivery/request_delivery.h"
#include "protocol/node/delivery/own_record.h"
#include "protocol/node/policies.h"
#include "protocol/node/delivery/pull_serving.h"
#include "protocol/node/delivery/pulling.h"
#include "protocol/node/pushing/pushing.h"
#include "protocol/node/delivery/record_exchange.h"
#include "protocol/node/request/kv_cache_chain.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/settings.h"

namespace protocol {

class Node {
public:
	// up: the device's link up, which the coordinators the device holds send through too
	Node(const Layout &l, const Link &k, const Settings &s, int id, NodeNetwork &n, Uplink &up, ComputeSide &c, NodeStorage &st,
	     CoordinatorRoleHost &h)
		: layout(l), link(k), set(s), id(id), net(n), cmp(c), store(st), coordinator_host(h), log(id, n), directory_(l, id), contacts(l, s, &log),
		  stored_shards_(store, cmp, link), assignment_(layout, set, id, clock_, log, counts_, directory_, contacts, cmp, store, stored_shards_),
		  transport(layout, link, set, id, net, up, clock_, contacts, directory_, assignment_.shard()),
		  checkpoints_(store, log, clock_, set, layout, id, assignment_.shard()),
		  shard_pulling_(assignment_.context(), link, counts_, log, stored_shards_, down),
		  rows_pulling_(assignment_.context(), link, counts_, transport, down), rows_giving(assignment_.context(), link, counts_, transport, store),
		  pushing_(assignment_.context(), link, counts_, transport, requests_),
		  own_record_(layout, set, id, clock_, log, assignment_, directory_, contacts, checkpoints_, requests_),
		  actions_(assignment_.context(), log, cmp), kv_cache_chain(assignment_.context(), cmp, checkpoints_, log, actions_),
		  computing(assignment_.context(), link, cmp, counts_, log, actions_, [this] { measure(); }),
		  coordinator_role(assignment_.context(), assignment_),
		  giving(assignment_.context(), link, counts_, transport, checkpoints_, stored_shards_),
		  pull_serving{ assignment_.context(), link, counts_, transport, own_record_, pushing_, giving, computing.allreduce_forms() },
		  checkpoint_copies{ assignment_.context(), counts_, transport, checkpoints_ },
		  bulk_pulling{ assignment_.context(), counts_, transport, checkpoints_, down, pushing_ }, bulk_pacing(bulk_pulling, link, shard_pulling_.receiving()),
		  pull_timing_{ assignment_.context(), pushing_ },
		  pulling{ assignment_.context(), link, counts_, transport, bulk_pulling, down, pull_timing_, pushing_ },
		  record_exchange(layout, link, set, id, clock_, counts_, directory_, assignment_, own_record_, transport, requests_)
	{
	}

	// Events (from the compute side: with the load epoch it was in); each sets the time first
	// its memory empty: incarnation counts its restarts from 1, stored: the shards its storage holds
	void start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed = {});
	void message(uint64_t t, Msg &&m);	// m.h.src: the sender (a node or a coordinator: Layout::is_node)
	void tick(uint64_t t);			// at least every tick_ns()
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }
	void woken(uint64_t t);		// asked for (NodeNetwork::wake_at): its link up free, as it reckons, or a decision's time come
	// ... and at t it is a decision's time: woken, it ticks (else what waits for its link up goes on)
	bool ticks_when_woken(uint64_t t) const { return clock_.started() && clock_.wakes_for_due(t); }
	// own: the partial sum's first bytes that are this node's own, which the all-reduce's value takes as they are, in
	// rank order (a node's share of a value put together; the head's best token, whose best is taken: all of it);
	// the rest is added word by word, and only that goes in slices. Of the handoff (handoff_allreduce) on a stage that
	// takes one, nothing: the step waits for the stage before's
	void partial_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
			 std::vector<char> &&partial, size_t own = 0);
	// what the compute side added of an all-reduce it was given (ComputeSide::allreduce_in): the sum, or this node's rank's
	// slice of it
	void sum_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
		     std::vector<char> &&sum);
	void done(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, StepResult &&result);
	// what the stage hands on of the step, as soon as it is made: before the last stage, to the next stage; at the last,
	// the input to the head (head_allreduce), made in the step before its all-reduce. head_made: on a node of another
	// stage, the best token of its shard's rows of the head's input (ComputeSide::head)
	void hidden_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step,
			std::vector<char> &&hidden);
	void head_made(uint64_t t, uint32_t load_epoch, uint32_t request_id, int32_t step, std::vector<char> &&argmax);
	void kv_cache_lost(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version);	// the compute side lost the KV cache
	void snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t n_past,
			    std::vector<char> &&blob);
	void checkpoint_read_done(uint64_t t, uint32_t request_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data);
	void checkpoint_written(uint64_t t, uint32_t request_id, int32_t q, int32_t step);	// the storage wrote it
	void loaded(uint64_t t, uint32_t load_epoch, bool ok);	// a shard load done, or not (node_records.cpp)
	// range r of shard q read from the storage for the nodes that pulled it (ok: its bytes `data`); written into it, pulled
	void shard_read_done(uint64_t t, int q, int r, bool ok, std::vector<char> &&data);
	void shard_written(uint64_t t, int q, int r);
	// the rows of request request_id's step `step` of the tables stage g reads, read from the storage for the node that
	// asked them (ok: their bytes `data`)
	void rows_read_done(uint64_t t, uint32_t request_id, int g, int32_t step, bool ok, std::vector<char> &&data);
	void coordinator_ended(uint64_t t, uint32_t request_id);	// its device's coordinator of the request ended by itself (CoordinatorRoleHost)

	// The run's givens
	const Layout &layout;
	const Link &link;
	const Settings &set;
	const int id;

	// What the simulation and the runtime read of it: its things and its requests, read-only (each is written by its
	// own methods, which the loop and the rules alone call)
	const std::map<uint32_t, RequestDelivery> &requests() const { return requests_; }
	// a request as this node has it, the spec's (nullptr: it has none)
	const NodeRequest *request(uint32_t request_id) const
	{
		auto it = requests_.find(request_id);
		return it == requests_.end() ? nullptr : &it->second.request;
	}
	const Assignment &assignment() const { return assignment_; }
	const ShardPulling &shard_pulling() const { return shard_pulling_; }
	const OwnRecord &own_record() const { return own_record_; }
	const NodeCounts &counts() const { return counts_; }
	const Directory &directory() const { return directory_; }
	const StoredCheckpoints &checkpoints() const { return checkpoints_; }
	const PullTimingParts &pull_timing() const { return pull_timing_; }
	const Policies &policies() const { return policies_; }
	const Pushing &pushing() const { return pushing_; }
	const NodeClock &clock() const { return clock_; }

private:
	// An event of the node's, from its start (the time set: NodeClock::event_at) to its end. What waits for its device's
	// link up goes at both (Transport::pace), as far as the link is free: at the start what earlier events queued, so that
	// its decisions see the link as it is now; at the end what it queued too, in the link's order (lane now first, as
	// sent), whatever order it was queued in. Nothing goes in between. What went at the start makes room for the asks
	// waiting their turn (BulkGiving::give_waiting): given then, so that the link up does not idle while one waits
	struct Event {
		Event(Node &n, uint64_t t) : n(n)
		{
			n.clock_.event_at(t);
			n.contacts.judge(n.clock_.now());	// who has failed, as of the event
			n.transport.pace();
			n.giving.give_waiting();
		}
		~Event() { n.transport.pace(); }
		Event(const Event &) = delete;
		Event &operator=(const Event &) = delete;
		Node &n;
	};

	// What the node is besides: its devices, its things, its requests and the rules. A thing's state is its own (only
	// its methods write it).
	NodeNetwork &net;
	ComputeSide &cmp;
	NodeStorage &store;
	CoordinatorRoleHost &coordinator_host;
	NodeClock clock_;	// each event sets the time it came at
	NodeLog log;
	NodeCounts counts_;
	// The others' records: whom to ask and whom to tell, and whom a lost value waits for (lost: a node it does not
	// have on a stage that can have the value is not waited for). Its records and its anti-entropy are the loop's
	// (node_records.cpp: learn, told)
	Directory directory_;
	Contacts contacts;	// what this node heard from each node and coordinator, and sent it (Transport's)
	std::map<uint32_t, RequestDelivery> requests_;	// a request's things are written by their own methods (request_delivery.h)
	StoredShards stored_shards_;	// the shards its storage holds
	Assignment assignment_;	// where it is: its shard, readiness, load
	Transport transport;
	Downlink down{ link, set };	// its link down: what came on it lately, the trips of the pieces it asked (BulkPulling's)
	StoredCheckpoints checkpoints_;	// those its storage holds
	ShardPulling shard_pulling_;	// a shard it is to load pulled into its storage
	TableRowsPulling rows_pulling_;	// on a stage that reads tables it does not hold, a step's rows of them
	TableRowsGiving rows_giving;	// ... and those it holds, read for others
	// pushing, an optimization, which the protocol's core knows only as Pushes (built before what takes it as Pushes: a
	// reference to it as its base is taken only once its construction has begun)
	Pushing pushing_;
	OwnRecord own_record_;	// what it says of itself, told
	Policies policies_{ assignment_.context(), link, store, requests_ };	// what the scheduling asks: when, how much
	// the rules, by layer: the request's actions, the KV cache chain, computing a step, the coordinator's role; and delivery's
	// rules. Of each rule of delivery that works on one request the node holds its part (XParts), and makes
	// the rule of it and the request where it is used.
	RequestActions actions_;
	KvCacheChain kv_cache_chain;
	Computing computing;
	CoordinatorRole coordinator_role;
	BulkGiving giving;
	PullServingParts pull_serving;
	CheckpointCopiesParts checkpoint_copies;
	BulkPullingParts bulk_pulling;
	BulkPacing bulk_pacing;
	PullTimingParts pull_timing_;
	PullingParts pulling;
	RecordExchange record_exchange;

	// ---- The node itself (node.cpp): a message as it came (the request it is of; a coordinator's poll), what is done
	// once every poll period, a request's part of a tick
	void handle(Msg &&m, int via);
	void shard_msg(Msg &m, const ReturnPath &from);
	void shard_pull_msg(const Msg &m, const ReturnPath &from);
	void rows_msg(Msg &m);
	void load_failed();
	RequestDelivery *request_of_msg(const Msg &m);
	void poll_msg(RequestDelivery &d, const Msg &m, const ReturnPath &from);
	void forward_poll(const NodeRequest &c, const PollMsg &poll, uint64_t attempt);
	void period();
	uint64_t period_at = 0;	// when the last poll period began (period)
	void tick_request(RequestDelivery &d);
	void push_copies();
	void judged(uint64_t now);
	std::set<std::pair<uint32_t, int>> failed;	// ... the requests whose coordinator it takes to have failed: (the request, -1)

	// A request's life, each event of it the request's actions (RequestActions, the KV cache chain's, computing's) and
	// then what follows of them (the reactions): a new attempt (its KV cache and values go, its tokens stay); over (its
	// coordinator has every token); expired (no coordinator asked about it for expire_s); its checkpoints dropped (Drop);
	// after its KV cache went, or one was taken; what delivery learned of what it waited for goes, as that changes
	void follow(RequestDelivery &d, uint64_t attempt);
	void over(RequestDelivery &d, int told_by = -1);	// told_by: the node whose record said so (-1: its coordinator)
	void expire(RequestDelivery &d);
	void drop_checkpoints(RequestDelivery &d, const CheckpointRetention &kept);
	void kv_cache_dropped(RequestDelivery &d);
	void kv_cache_taken(RequestDelivery &d);
	void wait_changed(RequestDelivery &d);

	// ---- Records, assignments and the coordinator's role (node_records.cpp): a record taken into the directory
	// (RecordExchange::learn), each request's part into its PeerRecords; the directory's anti-entropy (RecordExchange);
	// an assignment, refused or taken; the shard left (what goes with it, and the neighbours before told
	// after: leaving_shard, told_moved); the coordinator's role taken over when due (CoordinatorRole, Policies::take_over_due),
	// and held no more. The KV caches that can progress it knows of each request, for Assignment's guard and spare: its own
	// (peers: and its peers' in the request's attempt)
	void record_msg(const Msg &m, const ReturnPath &from);
	void record_in(const Msg &m, const ReturnPath &from, uint16_t why);
	std::vector<NodeProgress> can_progress_nodes(bool peers) const;
	void assign_msg(const Msg &m, const ReturnPath &from);
	std::vector<int> leaving_shard();
	void told_moved(std::vector<int> whom);
	void coordinator_role_due();
	void assign(int q, uint32_t request_id, int by);
	void move_to(int q);
	void take_over(const NodeRequest &c);
	void step_down(const NodeRequest &c, int to);
	void coordinator_role_ends(uint32_t request_id);

	// ---- Values (node_values.cpp): a value that came (taken: Computing::takes, Policies::early_room; its pieces: Pulling::piece_in),
	// its tokens, how long each is kept (Retain), the node's memory at its most
	void value_in(RequestDelivery &d, Msg &&m, const ReturnPath &from);
	void set_token(RequestDelivery &d, int32_t step, int32_t token, uint64_t made, bool mine, int from);
	void token_made(RequestDelivery &d, int32_t step);
	void drop_values(RequestDelivery &d);
	void measure();

	// ---- Computing (node_compute.cpp; the rules: Computing): the request that came; a value made here, or the slices
	// of a partial sum (pushed, then the nodes promised it told); the next step begun; the all-reduce gathered, what is made here pushed as it is made; what
	// it waits for looked at; the request the compute side gives back something of; a request given back where stage 0
	// has too many in their prompt at once (Policies::to_give_back); catching up begun
	void request_msg_in(RequestDelivery &d, Msg &&m);
	void request_in(RequestDelivery &d, const Msg &m);
	void value_made(RequestDelivery &d, const ValueName &n);
	void slices_made(RequestDelivery &d, uint32_t allreduce, int32_t step);
	void schedule(RequestDelivery &d);
	bool gather(RequestDelivery &d);
	void sum_made(RequestDelivery &d, const Computing::SumMade &s);
	void look_at_wait(RequestDelivery &d);	// what it waits for (wanted), looked at; what is missing pulled, asked for when all made
	RequestDelivery *request_of_kv_cache(uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version);
	RequestDelivery *computing_step(uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step);
	void give_back();
	void lag_begins(RequestDelivery &d);

	// ---- A request's KV cache across faults (node_kv_cache.cpp; the rules: KvCacheChain): its checkpoints and KV caches,
	// put to work. A checkpoint taken, kept and its copies pushed; one that came, kept if the storage has room for a
	// copy, or as its KV cache; a KV cache given to it
	void checkpoint_ready(RequestDelivery &d, std::vector<char> &&blob);
	void checkpoint_msg(RequestDelivery &d, Msg &m, const ReturnPath &from);
	void kv_cache_msg(RequestDelivery &d, Msg &m, const ReturnPath &from);
};

// What a node's tables that grow with the number of nodes take at most (the budget's: runtime/node/budget.h), by their
// entries, one a node each at most: what it heard from each node and sent it (Contacts: the contact, whether it is alive,
// its question pending, its record asked for, whether this node sends to it, its place among those due), the others'
// records (Directory: the entry, its places in the lists by shard, when it was told and taken; the stores by the layout),
// and of a request the others' records of it (PeerRecords: the record and the stages it keeps), the round trips of the
// nodes it asked (Downlink), what came straight from each (PeerArrivals) and how each answered (AskedPeers)
uint64_t node_tables_most(const Layout &layout);

}	// namespace protocol
