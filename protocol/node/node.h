// The protocol: every rule of the distributed system, for one node (docs/protocol.md). Single-threaded and
// deterministic: it does no I/O, reads no clock and computes nothing of the model. Events come in as calls
// (each with the time), effects go out through NodeIo. The simulation (simulator/) drives hundreds of them with
// a made-up network, made-up compute and virtual time; the runtime (runtime/) drives one per process with
// real ones.
//
// The whole of it: one data rule (a value is pulled by name, and taken from anyone who has it),
// two decisions (assign a node to a shard no node is on; recompute a request when a shard's state chain
// is broken), one place that makes them (the request's client, client.h, a role a node takes on: succession.h), one
// time that judges a fault (Settings::gone_ms). A node does six things (docs/protocol.md, "What a node does"):
//   stay on one shard: its home shard when its memory is empty, another only when assigned, none while its device
//      holds a request's client, which it takes over when it can be spared and hears of no client  (membership.h)
//   compute: ready, holding a request's state after step i - 1 and having step i's input, it
//      computes step i; every node of a shard computes, none is first among them        (node_compute.cpp)
//   keep the values it made for steps_kept steps                         (kept_values.h, node_values.cpp)
//   pull: lacking a value for a while, it pulls it by name; pulled from, it gives the value or its
//      record                                                                   (pulling.h, pull_serving.h)
//   tell its record every poll period to its neighbours, and to whoever asks                (own_record.h)
//   follow the attempt: it takes a greater attempt of a request, starting from the attempt's start: the
//      empty state, or the checkpoint of that step (a request's life, node.cpp; where a state comes from:
//      node_states.cpp)
// On top, features that can each be left out: pushing what was computed to those who will need it
// (pushing.h), the whole state given to a node of the same shard that lacks it (pull_serving.h), asking
// through a third node (transport.h, relay.h), the checks of an assignment (membership.h), checkpoints
// (node_states.cpp, state_recovery.h).
//
// Safety needs none of this: a value's name decides its bits, and the compute side takes a step's
// input only on the state before it. Whatever the rules do wrong costs time, never a wrong token.
//
// A node is three kinds of code. Its things each hold their own state, which only their own methods write, and
// conclude from it: the node's own (its clock, log and counts, its directory, contacts and transport, the checkpoints
// its storage holds, where it is: Membership, how many prompts it holds at once, its own record) and each request's
// (NodeRequest, node_request.h: what it waits for and was given, what it keeps, how far the others are, its steps, its
// state across faults, and who pushes it: pushers.h), which are pure: they read what they are given and send nothing.
// The rules Pushing, PullServing, BulkPulling and Pulling hold no state: they read and write a request's things and
// send. The core, Node, below, is the node itself: it takes
// the events and orders each one's calls, holds a request's life and the processes that run across a request's
// things (a value taken, a step begun and done, a state taken, a snapshot made), and alone calls the compute side.
// Its files go by the kind of event: node.cpp (events in, the tick, a request's life), node_records.cpp (records
// and assignments), node_values.cpp (values that come and are kept), node_compute.cpp (computing), node_states.cpp
// (checkpoints and whole states).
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
#include "protocol/node/directory.h"
#include "protocol/node/drop_rule.h"
#include "protocol/node/evidence.h"
#include "protocol/node/hold_rule.h"
#include "protocol/node/membership.h"
#include "protocol/node/need.h"
#include "protocol/node/node_clock.h"
#include "protocol/node/node_log.h"
#include "protocol/node/bulk_pulling.h"
#include "protocol/node/node_request.h"
#include "protocol/node/own_record.h"
#include "protocol/node/prompt_admission.h"
#include "protocol/node/pull_serving.h"
#include "protocol/node/pulling.h"
#include "protocol/node/pushing.h"
#include "protocol/node/stored_checkpoints.h"
#include "protocol/node/transport.h"
#include "protocol/settings.h"

struct ProtocolTest;	// what the protocol's tests set that no event sets as they need it (tests/protocol/harness.h)

namespace protocol {

class Node {
public:
	Node(const Layout &l, const Link &k, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st, ClientRoleHost &h)
		: lay(l), link(k), set(s), id(id), net(n), cmp(c), store(st), client_host(h), log(id, n), directory_(l, id), contacts_(l, s),
		  membership_(lay, set, id, clock_, log, counts_, directory_, contacts_, cmp, store),
		  transport_(lay, link, set, id, net, clock_, contacts_, directory_, membership_.shard()),
		  checkpoints_(store, transport_, counts_, log, clock_, set, lay, id, membership_.shard()),
		  own_record_(lay, set, id, clock_, membership_, directory_, contacts_, checkpoints_, transport_, requests_),
		  pushing_(membership_.facts(), link, net, counts_, transport_, checkpoints_, own_record_),
		  pull_serving(membership_.facts(), link, counts_, transport_, checkpoints_, own_record_, pushing_),
		  bulk_pulling_(membership_.facts(), link, counts_, log, transport_, checkpoints_, down_),
		  pulling_(membership_.facts(), counts_, log, transport_, pushing_, bulk_pulling_, down_)
	{
	}
	Node(const Layout &l, const Link &k, const Settings &s, int id, NodeIo &io, ClientRoleHost &h) : Node(l, k, s, id, io, io, io, h) {}

	// Events (from the compute side: with the load epoch it was in); each sets the time first
	// its memory empty: incarnation counts its restarts from 1, stored: the shards its storage holds
	void start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed = {});
	void message(uint64_t t, Msg &&m);	// m.h.src: the sender (a node or a client: Layout::is_node)
	void tick(uint64_t t);			// at least every tick_ns()
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }
	void woken(uint64_t t);		// asked for (NodeNetwork::wake_at): its link up free, as it reckons, or a decision's time come
	// own: the partial sum's first bytes that are this node's own, which the all-reduce's value takes as they are, in
	// rank order (a node's share of a value put together; the head's best token, whose best is taken: all of it);
	// the rest is added word by word, and only that goes in slices
	void partial_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce,
			 std::vector<char> &&partial, size_t own = 0);
	// what the compute side added of an all-reduce it was given (ComputeSide::allreduce_in): the sum, or this node's rank's
	// slice of it
	void sum_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce,
		     std::vector<char> &&sum);
	void done(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, StepResult &&d);
	// the head (HEAD_ALLREDUCE): the last stage's input to it, made in the step before its all-reduce; on a node of
	// another stage, the best token of its shard's rows of it (ComputeSide::head)
	void hidden_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step,
			std::vector<char> &&hidden);
	void head_made(uint64_t t, uint32_t load_epoch, uint32_t req_id, int32_t step, std::vector<char> &&best);
	void lost(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version);	// the compute side lost the state
	void snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t n_past,
			    std::vector<char> &&blob);
	void checkpoint_read_done(uint64_t t, uint32_t req_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data);
	void checkpoint_written(uint64_t t, uint32_t req_id, int32_t q, int32_t step);	// the storage wrote it
	void loaded(uint64_t t, uint32_t load_epoch, bool ok);	// a shard load done, or not (node_records.cpp)
	void stored(uint64_t t, int shard);			// a shard its storage now holds (node_records.cpp)
	void client_ended(uint64_t t, uint32_t req_id);	// its device's client of the request ended by itself (ClientRoleHost)

	// The run's givens
	const Layout &lay;
	const Link &link;
	const Settings &set;
	const int id;

	// What the simulation, the runtime and the tests read of it: its things and its requests, read-only (each is written
	// by its own methods, which the core and the rules alone call; a test sets what no event sets through ProtocolTest)
	const std::map<uint32_t, NodeRequest> &requests() const { return requests_; }
	const Membership &membership() const { return membership_; }
	const OwnRecord &own_record() const { return own_record_; }
	const NodeCounts &counts() const { return counts_; }
	const Directory &directory() const { return directory_; }
	const StoredCheckpoints &checkpoints() const { return checkpoints_; }
	const PromptAdmission &admission() const { return admission_; }
	const Contacts &contacts() const { return contacts_; }
	const Transport &transport() const { return transport_; }
	const Downlink &down() const { return down_; }
	const NodeClock &clock() const { return clock_; }
	const Pushing &pushing() const { return pushing_; }
	const Pulling &pulling() const { return pulling_; }
	// and what it concludes of a request: where it is and what it waits for, for a node that tells of a stall; how far
	// the last stage is in this attempt (the tokens it made, or its nodes' own records); the values it waits for now;
	// whether it would keep checkpoint X(q, step) of the request, were it sent it (StoredCheckpoints::keeps); whether
	// it takes the head's input of a step, on a node of a stage before the last (NodeRequest::takes_head_input)
	std::string describe_wait(const NodeRequest &c) const;
	int32_t top(const NodeRequest &c) const;
	std::vector<ValueName> wanted(const NodeRequest &c) const;
	bool keeps_checkpoint(const NodeRequest &c, int32_t q, int32_t step) const;
	bool takes_head_input(const NodeRequest &c, int32_t step) const;

private:
	friend struct ::ProtocolTest;

	// What the node is besides: its devices, its things, its requests and the rules. A thing's state is its own (only
	// its methods write it).
	NodeNetwork &net;
	ComputeSide &cmp;
	NodeStorage &store;
	ClientRoleHost &client_host;
	NodeClock clock_;	// each event sets the time it came at
	NodeLog log;
	NodeCounts counts_;
	// The others' records: whom to ask and whom to tell, and whom a dead end waits for (dead_end: a node it does not
	// have on a stage that can have the value is not waited for). Its records and its anti-entropy are the core's
	// (node_records.cpp: learn, told)
	Directory directory_;
	Contacts contacts_;	// what this node heard from each node and client, and sent it (Transport's)
	std::map<uint32_t, NodeRequest> requests_;	// a request's things are written by their own methods (node_request.h)
	Membership membership_;	// where it is: its shard, readiness, load
	Transport transport_;
	Downlink down_{ link, set };	// its link down: what came on it lately, the trips of the pieces it asked (BulkPulling's)
	StoredCheckpoints checkpoints_;	// those its storage holds
	OwnRecord own_record_;	// what it says of itself, told
	PromptAdmission admission_{ requests_, set };	// prompts_at_once
	Pushing pushing_;
	PullServing pull_serving;
	BulkPulling bulk_pulling_;
	Pulling pulling_;

	// ---- The node itself (node.cpp): when it last ran, a message as it came (the request it is of; a client's poll), a
	// request's part of a tick
	void ran(uint64_t t);
	void handle(Msg &&m, int via);
	NodeRequest *request_of_msg(const Msg &m);
	void pull_request_of(NodeRequest &c, const ReturnPath &from);
	Msg request_pull(const NodeRequest &c);
	void poll_msg(NodeRequest &c, const Msg &m, const ReturnPath &from);
	void tick_request(NodeRequest &c);

	// A request's life: a request as this node has it (a greater attempt taken); its start, where the hold rule says
	// (take_start); a new attempt; over (its client has every token); its state dropped (all: the head's values of no
	// state too); what it waits for ended, and dropped with the state
	NodeRequest &request_state(uint32_t req_id, uint64_t attempt);
	void take_start(NodeRequest &c);
	void new_attempt(NodeRequest &c, uint64_t attempt);
	void over(NodeRequest &c, int told_by = -1);	// told_by: the node whose record said so (-1: its client)
	void drop_state(NodeRequest &c, bool all = false);
	void wait_ends(NodeRequest &c);
	void waits_dropped(NodeRequest &c);

	// ---- Records, assignments and the client's role (node_records.cpp): taken into the directory, each request's part
	// into its PeerRecords (learn); an earlier life of this node learnt from them, and its neighbours told; the
	// directory's anti-entropy; an assignment, refused or taken (move_to); the shard left (what goes with it, and the
	// neighbours before told after: leaving_shard, told_moved); the client's role taken over when due, and held no more.
	// The usable states it knows of each request, for Membership's guard and spare: its own (peers: and its peers' in the
	// request's attempt)
	void record_msg(const Msg &m, const ReturnPath &from);
	void record_in(const Msg &m, const ReturnPath &from, uint16_t why);
	void learn(int x, int32_t shard, bool ready, uint64_t version);
	void learnt_self(uint64_t seen);
	std::vector<StayingNode> usable_states(bool peers) const;
	void versions_due();
	void digest_msg(const Msg &m);
	void versions_msg(const Msg &m);
	void records_of_msg(const Msg &m);
	void ready_answer(int x, int32_t q);
	void older_record(int src);
	void assign_msg(const Msg &m, const ReturnPath &from);
	void move_to(int q, int from);
	std::vector<int> leaving_shard(int q);
	void told_moved(std::vector<int> whom);
	void client_role_due();
	void take_client_role(NodeRequest &c);
	void client_role_ends(uint32_t req_id);
	void requests_lacked();
	// The rules, asked (docs/protocol.md): what this node's evidence says of the request (Evidence: its records, the
	// others' records, what the client's polls told on); the hold rule, its conclusions kept in the request
	// (StateRecovery: whether its shard must start over and its start state, the state source, the outputs of its
	// stage to pull), asked every tick and when the state or the evidence changes; whether step i is allowed now
	// (StepTowardMustMakeOrFront, and NoShardMustStartOver)
	Evidence build_evidence(const NodeRequest &c) const;
	void conclude_recovery(NodeRequest &c);
	bool step_allowed(const NodeRequest &c, int32_t i) const;

	// ---- Values (node_values.cpp): a value that came; the values it holds of a request (KeptValues, IncomingValues),
	// its tokens, and which are kept (the drop rule: drop_unneeded_values)
	void value_in(NodeRequest &c, Msg &&m, const ReturnPath &from);
	void keep_value(NodeRequest &c, const ValueName &n, Msg &&m);
	bool piece_in(NodeRequest &c, const ValueName &n, Msg &m, const ReturnPath &from);
	bool takes(const NodeRequest &c, const ValueName &n, const Msg &m) const;
	bool early_room(const NodeRequest &c, const Msg &m, int32_t next, int allreduces_done) const;
	void set_token(NodeRequest &c, int32_t step, int32_t token, uint64_t made, bool mine);
	void values_dropped(NodeRequest &c, bool all);
	void drop_unneeded_values(NodeRequest &c);
	void measure();

	// ---- Computing (node_compute.cpp): when a step begins (the node ready, holding the state after the step before
	// and the step's input), the all-reduces gathered (AllreducePlan), a step done and what it hands on, the head
	// through the stage's partner, what a step waits for (wanted); and a request given back where stage 0 has too many
	// in their prompt at once (PromptAdmission). What the steps are: the request that came, and the shape a value
	// handed on says (RequestShape)
	void shape_in(NodeRequest &c, int32_t M, int32_t last);
	void request_in(NodeRequest &c, const Msg &m);
	void wait_for(NodeRequest &c);		// what it waits for (wanted), looked at; what is lost pulled, asked for when all made
	void head_next(NodeRequest &c);
	void state_forgotten(NodeRequest &c);
	void state_taken(NodeRequest &c, int32_t step, int32_t n_past);
	NodeRequest *of_state(uint32_t load_epoch, uint32_t req_id, uint32_t state_version);
	NodeRequest *computing_step(uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step);
	void advance(NodeRequest &c);
	bool job_from_tokens(NodeRequest &c, int32_t i, StepJob &j);
	bool job_from_input(NodeRequest &c, int g, int32_t i, StepJob &j);
	bool gathered(NodeRequest &c, const AllreduceSegment &s);
	void gather(NodeRequest &c);
	void reduce_gathered(NodeRequest &c);
	bool reduce_segment(NodeRequest &c, const AllreduceSegment &s);
	void summed(NodeRequest &c, uint32_t allreduce, const ValueName &sum);
	void summed_slices(NodeRequest &c, uint32_t allreduce);
	void gone_partials(NodeRequest &c, uint32_t allreduce);
	// how many requests a node of stage 0 has in their prompt at once (prompts_at_once): one given back
	void give_back();
	void lag_begins(NodeRequest &c);

	// ---- A request's state across faults (node_states.cpp): its checkpoints and whole states, put to work
	// Take and keep: the checkpoint of a step taken, kept, and its copies pushed; one that came
	void take_checkpoint(NodeRequest &c, int32_t step);
	void checkpoint_ready(NodeRequest &c, std::vector<char> &&blob);
	void checkpoint_msg(NodeRequest &c, Msg &m, const ReturnPath &from);
	bool copy_room(const Msg &m) const;
	// The common checkpoint, as a poll tells it, and what goes below the drop line it makes
	void common_heard(NodeRequest &c, uint64_t attempt, int32_t common, int32_t below);
	// this node no longer on the shard
	void shard_left(NodeRequest &c);
	// Drop: a request's checkpoints before a step, of every shard
	void drop_checkpoints(uint32_t req_id, int32_t below);
	// Get: its own checkpoint or the empty state, taken; a checkpoint as its state (false: not one)
	void from_checkpoint(NodeRequest &c);
	void take_empty(NodeRequest &c);
	bool restore_checkpoint(NodeRequest &c, int32_t step, const std::vector<char> &data, int from);
	// State transfer: the snapshot dropped with the state; one begun after a step; a whole state asked of this node, or
	// given to it
	void snapshot_dropped(NodeRequest &c);
	bool snapshot_after(NodeRequest &c, int32_t step);
	void state_req_msg(NodeRequest &c, const Msg &m, const ReturnPath &from);
	void state_msg(NodeRequest &c, Msg &m, const ReturnPath &from);
	// a whole state: its own or another node's checkpoint, or a node of its shard's (state transfer: with the
	// values it made that it keeps, transfer_values)
	Snapshot state_of(const NodeRequest &c, int32_t upto, std::vector<char> &&blob, bool values = false) const;
	void take_state(NodeRequest &c, int32_t step, Snapshot &&s);
};

}	// namespace protocol
