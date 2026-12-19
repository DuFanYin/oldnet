// The protocol: every rule of the distributed system, for one node (docs/protocol.md). Single-threaded and
// deterministic: it does no I/O, reads no clock and computes nothing of the model. Events come in as calls
// (each with the time), effects go out through protocol/io.h's NodeNetwork, ComputeSide and NodeStorage.
//
// Safety rests on two facts alone: a value's name decides its bits, and the compute side takes a step's input only
// on the KV cache before it. Whatever the rules do wrong costs time, never a wrong token.
//
// Node, below, is the loop: it takes the events, orders each one's calls to the rules, and holds a request's life.
// Its files go by the kind of event: node.cpp (events in, the tick, a request's life), node_records.cpp (records
// and assignments, the coordinator's role), node_values.cpp (values that come and are kept), node_compute.cpp (computing),
// node_states.cpp (the KV cache chain: checkpoints and KV caches).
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
#include "protocol/node/delivery/checkpoint_copies.h"
#include "protocol/node/request/coordinator_role.h"
#include "protocol/node/step/computing.h"
#include "protocol/node/delivery/node_request.h"
#include "protocol/node/delivery/own_record.h"
#include "protocol/node/prompt_admission.h"
#include "protocol/node/delivery/pull_serving.h"
#include "protocol/node/delivery/pulling.h"
#include "protocol/node/pushing/pushing.h"
#include "protocol/node/delivery/record_exchange.h"
#include "protocol/node/kv_cache/kv_cache_chain.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/settings.h"

namespace protocol {

class Node {
public:
	Node(const Layout &l, const Link &k, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st, CoordinatorRoleHost &h)
		: layout(l), link(k), set(s), id(id), net(n), cmp(c), store(st), coordinator_host(h), log(id, n), directory_(l, id), contacts_(l, s),
		  assignment_(layout, set, id, clock_, log, counts_, directory_, contacts_, cmp, store),
		  transport_(layout, link, set, id, net, clock_, contacts_, directory_, assignment_.shard()),
		  checkpoints_(store, log, clock_, set, layout, id, assignment_.shard()),
		  own_record_(layout, set, id, clock_, log, assignment_, directory_, contacts_, checkpoints_, requests_),
		  kv_cache_chain_(assignment_.context(), cmp, checkpoints_, log),
		  computing_(assignment_.context(), link, cmp, counts_, log, [this] { measure(); }),
		  coordinator_role_(assignment_.context(), link, assignment_),
		  pushing_(assignment_.context(), link, counts_, transport_),
		  pull_serving(assignment_.context(), link, counts_, transport_, checkpoints_, own_record_, kv_cache_chain_, pushing_),
		  checkpoint_copies_(assignment_.context(), counts_, transport_, checkpoints_),
		  bulk_pulling_(assignment_.context(), link, counts_, log, transport_, checkpoints_, down_, pushing_),
		  pull_timing_(assignment_.context(), pushing_),
		  pulling_(assignment_.context(), link, counts_, log, transport_, bulk_pulling_, down_, pull_timing_, pushing_),
		  record_exchange_(layout, link, set, id, clock_, counts_, directory_, assignment_, own_record_, transport_, requests_)
	{
	}

	// Events (from the compute side: with the load epoch it was in); each sets the time first
	// its memory empty: incarnation counts its restarts from 1, stored: the shards its storage holds
	void start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed = {});
	void message(uint64_t t, Msg &&m);	// m.h.src: the sender (a node or a coordinator: Layout::is_node)
	void tick(uint64_t t);			// at least every tick_ns()
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }
	void woken(uint64_t t);		// asked for (NodeNetwork::wake_at): its link up free, as it reckons, or a decision's time come
	// own: the partial sum's first bytes that are this node's own, which the all-reduce's value takes as they are, in
	// rank order (a node's share of a value put together; the head's best token, whose best is taken: all of it);
	// the rest is added word by word, and only that goes in slices
	void partial_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
			 std::vector<char> &&partial, size_t own = 0);
	// what the compute side added of an all-reduce it was given (ComputeSide::allreduce_in): the sum, or this node's rank's
	// slice of it
	void sum_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
		     std::vector<char> &&sum);
	void done(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, StepResult &&d);
	// the head (head_allreduce): the last stage's input to it, made in the step before its all-reduce; on a node of
	// another stage, the best token of its shard's rows of it (ComputeSide::head)
	void hidden_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step,
			std::vector<char> &&hidden);
	void head_made(uint64_t t, uint32_t load_epoch, uint32_t request_id, int32_t step, std::vector<char> &&argmax);
	void kv_cache_lost(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version);	// the compute side lost the KV cache
	void snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t n_past,
			    std::vector<char> &&blob);
	void checkpoint_read_done(uint64_t t, uint32_t request_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data);
	void checkpoint_written(uint64_t t, uint32_t request_id, int32_t q, int32_t step);	// the storage wrote it
	void loaded(uint64_t t, uint32_t load_epoch, bool ok);	// a shard load done, or not (node_records.cpp)
	void stored(uint64_t t, int shard);			// a shard its storage now holds (node_records.cpp)
	void coordinator_ended(uint64_t t, uint32_t request_id);	// its device's coordinator of the request ended by itself (CoordinatorRoleHost)

	// The run's givens
	const Layout &layout;
	const Link &link;
	const Settings &set;
	const int id;

	// What the simulation and the runtime read of it: its things and its requests, read-only (each is written by its
	// own methods, which the loop and the rules alone call)
	const std::map<uint32_t, NodeRequest> &requests() const { return requests_; }
	const Assignment &assignment() const { return assignment_; }
	const OwnRecord &own_record() const { return own_record_; }
	const NodeCounts &counts() const { return counts_; }
	const Directory &directory() const { return directory_; }
	const StoredCheckpoints &checkpoints() const { return checkpoints_; }
	const PullTiming &pull_timing() const { return pull_timing_; }
	const PromptAdmission &admission() const { return admission_; }
	const NodeClock &clock() const { return clock_; }

private:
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
	Contacts contacts_;	// what this node heard from each node and coordinator, and sent it (Transport's)
	std::map<uint32_t, NodeRequest> requests_;	// a request's things are written by their own methods (node_request.h)
	Assignment assignment_;	// where it is: its shard, readiness, load
	Transport transport_;
	Downlink down_{ link, set };	// its link down: what came on it lately, the trips of the pieces it asked (BulkPulling's)
	StoredCheckpoints checkpoints_;	// those its storage holds
	OwnRecord own_record_;	// what it says of itself, told
	PromptAdmission admission_{ requests_, set };	// prompts_at_once
	// the rules, by layer: the KV cache chain, computing a step, the coordinator's role; pushing, an optimization, which
	// the protocol's core knows only as Pushes, and getting there's rules (pushing built before them: a reference to it as
	// Pushes is taken only once its construction has begun)
	KvCacheChain kv_cache_chain_;
	Computing computing_;
	CoordinatorRole coordinator_role_;
	Pushing pushing_;
	PullServing pull_serving;
	CheckpointCopies checkpoint_copies_;
	BulkPulling bulk_pulling_;
	PullTiming pull_timing_;
	Pulling pulling_;
	RecordExchange record_exchange_;

	// ---- The node itself (node.cpp): when it last ran, a message as it came (the request it is of; a coordinator's poll), a
	// request's part of a tick
	void ran(uint64_t t);
	void handle(Msg &&m, int via);
	NodeRequest *request_of_msg(const Msg &m);
	void pull_request_of(NodeRequest &c, const ReturnPath &from);
	Msg request_pull(const NodeRequest &c);
	void poll_msg(NodeRequest &c, const Msg &m, const ReturnPath &from);
	void tick_request(NodeRequest &c);
	void judged(uint64_t now);
	std::set<std::pair<uint32_t, int>> failed_;	// ... the endpoints it takes to have failed: (0, a node), (a request, -1)

	// A request's life: a request as this node has it (a greater attempt taken); its attempt's start taken; a new
	// attempt (its KV cache and values go, its tokens stay); over (its coordinator has every token); its KV cache dropped (the
	// values stay); what it waits for ended, and dropped with the KV cache
	NodeRequest &request_at(uint32_t request_id, uint64_t attempt);
	void take_start(NodeRequest &c);
	void follow(NodeRequest &c, uint64_t attempt);
	void over(NodeRequest &c, int told_by = -1);	// told_by: the node whose record said so (-1: its coordinator)
	void drop_kv_cache(NodeRequest &c);
	void drop_checkpoints(NodeRequest &c, const CheckpointRetention &kept);
	void wait_ends(NodeRequest &c);
	void waits_dropped(NodeRequest &c);

	// ---- Records, assignments and the coordinator's role (node_records.cpp): a record taken into the directory
	// (RecordExchange::learn), each request's part into its PeerRecords; the directory's anti-entropy (RecordExchange);
	// an assignment, refused or taken (move_to); the shard left (what goes with it, and the neighbours before told
	// after: leaving_shard, told_moved); the coordinator's role taken over when due (CoordinatorRole), and held no more. The
	// KV caches that can progress it knows of each request, for Assignment's guard and spare: its own (peers: and its peers' in the
	// request's attempt)
	void record_msg(const Msg &m, const ReturnPath &from);
	void record_in(const Msg &m, const ReturnPath &from, uint16_t why);
	std::vector<NodeProgress> can_progress_nodes(bool peers) const;
	void assign_msg(const Msg &m, const ReturnPath &from);
	void move_to(int q, int from);
	std::vector<int> leaving_shard();
	void told_moved(std::vector<int> whom);
	void coordinator_role_due();
	void take_coordinator_role(NodeRequest &c);
	void coordinator_role_ends(uint32_t request_id);
	void requests_lacked();

	// ---- Values (node_values.cpp): a value that came (taken: Computing::takes; its pieces: Pulling::piece_in), its
	// tokens, how long each is kept (Retain), the node's memory at its most
	void value_in(NodeRequest &c, Msg &&m, const ReturnPath &from);
	void set_token(NodeRequest &c, int32_t step, int32_t token, uint64_t made, bool mine, int from);
	void drop_values(NodeRequest &c);
	void measure();

	// ---- Computing (node_compute.cpp; the rules: Computing): the request that came; a value made here (pushed, then the
	// nodes promised it told); the next step begun; the all-reduce gathered, what is made here pushed as it is made; what
	// it waits for looked at; the request the compute side gives back something of; a request given back where stage 0
	// has too many in their prompt at once (PromptAdmission); catching up begun
	void request_in(NodeRequest &c, const Msg &m);
	void value_made(NodeRequest &c, const ValueName &n);
	void advance(NodeRequest &c);
	void gather(NodeRequest &c);
	void wait_for(NodeRequest &c);		// what it waits for (wanted), looked at; what is missing pulled, asked for when all made
	NodeRequest *request_of_kv_cache(uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version);
	NodeRequest *computing_step(uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step);
	void give_back();
	void lag_begins(NodeRequest &c);

	// ---- A request's KV cache across faults (node_states.cpp; the rules: KvCacheChain): its checkpoints and KV caches,
	// put to work. A checkpoint taken, kept and its copies pushed; one that came, kept if the storage has room for a
	// copy; one as its KV cache; the snapshot dropped with the KV cache; a KV cache given to it, and taken
	void checkpoint_ready(NodeRequest &c, std::vector<char> &&blob);
	void checkpoint_msg(NodeRequest &c, Msg &m, const ReturnPath &from);
	bool copy_room(const Msg &m) const;
	bool restore_checkpoint(NodeRequest &c, int32_t step, const std::vector<char> &data, int from);
	void snapshot_dropped(NodeRequest &c);
	void kv_cache_msg(NodeRequest &c, Msg &m, const ReturnPath &from);
	void take_kv_cache(NodeRequest &c, int32_t step, Snapshot &&s);
};

}	// namespace protocol
