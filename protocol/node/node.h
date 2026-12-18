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
//   keep the values it made until every shard's front is steps_kept past them (value_store.h, node_values.cpp)
//   pull: lacking a value for a while, it pulls it by name; pulled from, it gives the value or its
//      record                                                        (pull_timing.h, pulling.h, pull_serving.h)
//   tell its record every poll period to its neighbours, and to whoever asks       (own_record.h, record_exchange.h)
//   follow the attempt: it takes a greater attempt of a request, starting from the attempt's start: the
//      empty state, or the checkpoint of that step (a request's life, node.cpp; the state chain: state_chain.h,
//      node_states.cpp)
// On top, features that can each be left out: pushing what was computed to those who will need it
// (pushing.h), the whole state given to a node of the same shard that lacks it (state_transfer.h, pull_serving.h),
// asking through a third node (transport.h, relay.h), the checks of an assignment (membership.h), checkpoints
// (shard_state.h, checkpoint_replication.h, state_recovery.h, node_states.cpp).
//
// Safety needs none of this: a value's name decides its bits, and the compute side takes a step's
// input only on the state before it. Whatever the rules do wrong costs time, never a wrong token.
//
// A node is three kinds of code. Its things each hold their own state, which only their own methods write, and
// conclude from it: the node's own (its clock, log and counts, its directory, contacts and transport, the checkpoints
// its storage holds, where it is: Membership, how many prompts it holds at once, its own record) and each request's
// (NodeRequest, node_request.h, in slices by layer: the state chain's, KvCacheRequest; computing's, StepRequest; and
// how it is delivered), which are pure: they read what they are given and send nothing. The rules hold no state and
// are one or more to a layer: of the state chain, StateChain; of computing, Computing; of the client's role,
// ClientRole; of getting there, Pushing, PullServing, BulkPulling, PullTiming, Pulling and RecordExchange. They read
// and write a request's things and read the node's facts; those of the state chain and of computing call the compute
// side, those of getting there send. A rule's conclusion that another layer acts on is given back to the core, which
// acts on it. The core, Node, below, is the node itself: it takes the events, orders each one's calls to the rules,
// and holds a request's life.
// Its files go by the kind of event: node.cpp (events in, the tick, a request's life), node_records.cpp (records
// and assignments, the client's role), node_values.cpp (values that come and are kept), node_compute.cpp (computing),
// node_states.cpp (the state chain: checkpoints and whole states).
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/io.h"
#include "layout/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/assignment/membership.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/delivery/bulk_pulling.h"
#include "protocol/node/request/client_role.h"
#include "protocol/node/step/computing.h"
#include "protocol/node/delivery/node_request.h"
#include "protocol/node/delivery/own_record.h"
#include "protocol/node/prompt_admission.h"
#include "protocol/node/delivery/pull_serving.h"
#include "protocol/node/delivery/pulling.h"
#include "protocol/node/delivery/pushing.h"
#include "protocol/node/delivery/record_exchange.h"
#include "protocol/node/kv_cache/state_chain.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/settings.h"

struct ProtocolTest;	// what the protocol's tests set that no event sets as they need it (tests/protocol/harness.h)

namespace protocol {

class Node {
public:
	Node(const Layout &l, const Link &k, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st, ClientRoleHost &h)
		: lay(l), link(k), set(s), id(id), net(n), cmp(c), store(st), client_host(h), log(id, n), directory_(l, id), contacts_(l, s),
		  membership_(lay, set, id, clock_, log, counts_, directory_, contacts_, cmp, store),
		  transport_(lay, link, set, id, net, clock_, contacts_, directory_, membership_.shard()),
		  checkpoints_(store, log, clock_, set, lay, id, membership_.shard()),
		  own_record_(lay, set, id, clock_, log, membership_, directory_, contacts_, checkpoints_, requests_),
		  state_chain_(membership_.facts(), cmp, checkpoints_, log),
		  computing_(membership_.facts(), link, cmp, counts_, log, [this] { measure(); }),
		  client_role_(membership_.facts(), link, membership_),
		  pushing_(membership_.facts(), link, net, counts_, transport_, checkpoints_, own_record_),
		  pull_serving(membership_.facts(), link, counts_, transport_, checkpoints_, own_record_, pushing_, state_chain_),
		  bulk_pulling_(membership_.facts(), link, counts_, log, transport_, checkpoints_, down_),
		  pull_timing_(membership_.facts(), pushing_),
		  pulling_(membership_.facts(), link, counts_, log, transport_, pushing_, bulk_pulling_, down_, pull_timing_),
		  record_exchange_(lay, link, set, id, clock_, counts_, directory_, membership_, own_record_, transport_, requests_)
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
	const StateChain &state_chain() const { return state_chain_; }
	const Pushing &pushing() const { return pushing_; }
	const PullServing &serving() const { return pull_serving; }
	const Pulling &pulling() const { return pulling_; }
	const PullTiming &pull_timing() const { return pull_timing_; }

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
	// the rules, by layer: the state chain, computing a step, the client's role; getting there
	StateChain state_chain_;
	Computing computing_;
	ClientRole client_role_;
	Pushing pushing_;
	PullServing pull_serving;
	BulkPulling bulk_pulling_;
	PullTiming pull_timing_;
	Pulling pulling_;
	RecordExchange record_exchange_;

	// ---- The node itself (node.cpp): when it last ran, a message as it came (the request it is of; a client's poll), a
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
	// attempt (its state and values go, its tokens stay); over (its client has every token); its state dropped (the
	// values stay); what it waits for ended, and dropped with the state
	NodeRequest &request_state(uint32_t req_id, uint64_t attempt);
	void take_start(NodeRequest &c);
	void new_attempt(NodeRequest &c, uint64_t attempt);
	void over(NodeRequest &c, int told_by = -1);	// told_by: the node whose record said so (-1: its client)
	void drop_state(NodeRequest &c);
	void drop_checkpoints(NodeRequest &c, const CheckpointsKept &kept);
	void wait_ends(NodeRequest &c);
	void waits_dropped(NodeRequest &c);

	// ---- Records, assignments and the client's role (node_records.cpp): a record taken into the directory
	// (RecordExchange::learn), each request's part into its PeerRecords; the directory's anti-entropy (RecordExchange);
	// an assignment, refused or taken (move_to); the shard left (what goes with it, and the neighbours before told
	// after: leaving_shard, told_moved); the client's role taken over when due (ClientRole), and held no more. The
	// usable states it knows of each request, for Membership's guard and spare: its own (peers: and its peers' in the
	// request's attempt)
	void record_msg(const Msg &m, const ReturnPath &from);
	void record_in(const Msg &m, const ReturnPath &from, uint16_t why);
	std::vector<StayingNode> usable_states(bool peers) const;
	void assign_msg(const Msg &m, const ReturnPath &from);
	void move_to(int q, int from);
	std::vector<int> leaving_shard();
	void told_moved(std::vector<int> whom);
	void client_role_due();
	void take_client_role(NodeRequest &c);
	void client_role_ends(uint32_t req_id);
	void requests_lacked();

	// ---- Values (node_values.cpp): a value that came (taken: Computing::takes; its pieces: Pulling::piece_in), its
	// tokens, how long each is kept (Keep), the node's memory at its most
	void value_in(NodeRequest &c, Msg &&m, const ReturnPath &from);
	void set_token(NodeRequest &c, int32_t step, int32_t token, uint64_t made, bool mine, int from);
	void trim(NodeRequest &c);
	void measure();

	// ---- Computing (node_compute.cpp; the rules: Computing): the request that came; the next step begun; the
	// all-reduce gathered, what is made here pushed as it is made; what it waits for looked at; the request the compute
	// side gives back something of; a request given back where stage 0 has too many in their prompt at once
	// (PromptAdmission); catching up begun
	void request_in(NodeRequest &c, const Msg &m);
	void advance(NodeRequest &c);
	void gather(NodeRequest &c);
	void wait_for(NodeRequest &c);		// what it waits for (wanted), looked at; what is lost pulled, asked for when all made
	NodeRequest *of_state(uint32_t load_epoch, uint32_t req_id, uint32_t state_version);
	NodeRequest *computing_step(uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step);
	void give_back();
	void lag_begins(NodeRequest &c);

	// ---- A request's state across faults (node_states.cpp; the rules: StateChain): its checkpoints and whole states,
	// put to work. A checkpoint taken, kept and its copies pushed; one that came, kept if the storage has room for a
	// copy; one as its state; the snapshot dropped with the state; a whole state given to it, and taken
	void checkpoint_ready(NodeRequest &c, std::vector<char> &&blob);
	void checkpoint_msg(NodeRequest &c, Msg &m, const ReturnPath &from);
	bool copy_room(const Msg &m) const;
	bool restore_checkpoint(NodeRequest &c, int32_t step, const std::vector<char> &data, int from);
	void snapshot_dropped(NodeRequest &c);
	void state_msg(NodeRequest &c, Msg &m, const ReturnPath &from);
	void take_state(NodeRequest &c, int32_t step, Snapshot &&s);
};

}	// namespace protocol
