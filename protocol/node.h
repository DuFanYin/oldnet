// A node (spec/2-decisions/): one loop that reconciles. What comes in
// goes to one place: what it is told is joined, what a node says of itself replaces what it said before (by its
// echo), a value is put where it is missing. Then, from its state, the node does what it can now (settle: the spec's
// actions, in order) and asks for what it lacks. It keeps no sessions: no one is waited for by name, nothing is
// acknowledged; a question leaves no trace on the node asked but what it is asked to make, what waits for its link up
// and, where asks are kept, the ask for what it is to have. A value still missing is asked again: of a node that holds
// it while one is known, else of each that may in its turn.
//
// Its state is nested by how long it lives: the process (its shard, what it loaded, what its storage holds, what it heard
// of the others, the coordinator's role); its lanes, each told of one request at a time; a request's run in a lane (the
// request itself, its tokens, what it asks and gives of it), from its admission until it is over; the attempt (the KV
// cache, the step being computed, the request's values). When an outer one changes, the inner is made anew, not emptied
// piece by piece. The compute side's answers carry the load epoch, the run and the KV cache's version they were asked in:
// one of an earlier is not taken, so a new attempt or a new start may cut a step short at any time.
//
// Requests at once share the process and nothing else. What moves the node (another shard, the coordinator's role) is of
// the process, by what a node of its shard answered and nothing of a lane's (spare), and lets every lane's KV cache go at
// once; the rest is each lane's own, as if it were alone.
//
// It holds the coordinator's role itself (TakeOver, StepDown), for every request and between them: then it serves no
// shard, asks every node in turn, admits requests into the lanes and decides (rules.h); everything the coordinator keeps
// is in what every node is told, so the next one in the order takes over with no handover. Its storage is the device's
// all the while: what it holds is given to who asks, and what it is to hold and does not is pulled, as under no role.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <list>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "protocol/serving/checkpoints.h"
#include "protocol/transport/datagram.h"
#include "protocol/evidence/evidence.h"
#include "protocol/exchange/asking.h"
#include "protocol/exchange/fetch.h"
#include "protocol/exchange/give.h"
#include "protocol/exchange/giving.h"
#include "protocol/exchange/sources.h"
#include "protocol/base/graph.h"
#include "protocol/io/compute.h"
#include "protocol/io/network.h"
#include "protocol/io/storage.h"
#include "protocol/base/layout.h"
#include "protocol/evidence/peers.h"
#include "protocol/evidence/sender.h"
#include "protocol/base/request_steps.h"
#include "protocol/serving/logs_exchange.h"
#include "protocol/serving/residence.h"
#include "protocol/serving/run.h"
#include "protocol/serving/run_exchange.h"
#include "protocol/serving/weights_exchange.h"
#include "protocol/coordinator/coordinator.h"
#include "protocol/coordinator/rules.h"
#include "protocol/base/settings.h"
#include "protocol/transport/uplink.h"
#include "protocol/exchange/values.h"

namespace protocol {

// ---- What drives a node (Node::input): one input at a time, each with the device's time. A datagram came (Arrived); it
// is time (Due); its compute side answers (Computed); its storage answers (Stored). Nothing else comes in.
// it is time: the node's tick (at least every Node::tick_ns), or its link up is to be given more (Node::link_free_at)
struct Due {
	enum class Of : uint8_t { tick, link } of = Of::tick;
};

class Node {
public:
	// l, m: the group's layout and the model's shape on it, as whoever deploys the group has them
	Node(const Layout &l, const ModelShape &m, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st);
	Node(const Node &) = delete;
	Node &operator=(const Node &) = delete;
	const Layout &layout;
	const Terms terms;	// the group's
	const Switches switches;
	const Timing times;
	const uint32_t group;	// the group's identity: what its datagrams begin with
	const bool verify;	// what it keeps from one settling to the next is made anew each time and compared (Settings::verify)
	const int id;

	// ---- what drives it. Each comes with the device's time t.
	// the process starts, in its life (Life: its storage's incarnation, one more than the last, and a draw of its own);
	// its storage holds these shards' weights, these stages' tables, and these checkpoints
	void start(uint64_t t, Life life, const std::set<int> &stored, const std::set<int> &tables, const std::vector<StoredCheckpoint> &checkpointed = {});
	// One input: a datagram came; it is time (its tick, at least every tick_ns(); or its link up is to
	// be given more, at link_free_at()); its compute side answers; its storage answers
	void input(uint64_t t, Arrived &&in);
	void input(uint64_t t, const Due &in);
	void input(uint64_t t, Computed &&in);
	void input(uint64_t t, Stored &&in);
	uint64_t tick_ns() const { return times.tick; }
	// Its link up: when it is to be called for it before its next tick (0: not before). What waits there that no step
	// waits for (a snapshot's pieces, a shard's weights') is handed to the link only as it comes free, so who drives the
	// node calls it then, Timing::late after at most (Uplink::wanted_at); that call makes nothing else go on
	uint64_t link_free_at() const { return up.wanted_at(); }

	// ---- what it is, as the simulation reads it: of itself; and of its lanes (0 .. lanes() - 1)
	const Self &self() const { return self_; }
	bool role() const { return coordinator_.has_value(); }
	int32_t shard() const { return res.shard; }
	bool shard_loaded() const { return res.ready(); }
	int lanes() const { return (int)lanes_.size(); }
	uint64_t asking_since(int k) const { return coordinator_ ? coordinator_->asking_since(k) : 0; }	// (the coordinator's)
	const Told &told(int k) const { return lanes_[(size_t)k].told; }
	const LaneRecord &record(int k) const { return lanes_[(size_t)k].rec; }
	uint32_t run_no(int k) const { return lanes_[(size_t)k].run ? lanes_[(size_t)k].run->id.no : 0; }	// 0: none
	std::map<int32_t, int32_t> tokens(int k) const	// by step
	{
		return lanes_[(size_t)k].run ? lanes_[(size_t)k].run->tokens : std::map<int32_t, int32_t>{};
	}
	// ... whether its memory has a value of the lane's request, whole
	bool has(int k, const Name &n) const { return lanes_[(size_t)k].held(n) != nullptr; }
	// ... a request's log at a stage in its storage, as its list says (null: none); how far the lane's log is put
	const Log *log(const LogId &id) const { return logs.find(id); }
	LogTo log_to(int k) const { return lanes_[(size_t)k].log_to(); }
	// the node on whose word it left the shard it was on last (-1: it left none)
	int32_t spared_by() const { return left_on; }
	// What it did: the attempts it started as the coordinator, the steps its storage held
	// back (steps_unwritten_most), the requests it admitted, the checkpoints it completed, the
	// shards it left for another, the coordinator's role taken over; datagrams in and out, the bytes out; the pieces that
	// came, and of them those of what it held or no longer asked. Each named once, in NODE_COUNTS; each() gives every one
	// with its name
#define NODE_COUNTS(X) \
	X(recomputations) X(steps_held_back) X(admissions) X(checkpoints_completed) X(moves) X(take_overs) X(datagrams_in) X(datagrams_out) X(bytes_out) X(pieces_in) X(pieces_unused)
	struct Counts {
#define X(n) uint64_t n = 0;
		NODE_COUNTS(X)
#undef X
		Counts &operator+=(const Counts &o)
		{
#define X(n) n += o.n;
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
	const Counts &counts() const { return counts_; }
	const Evidence &evidence() const { return peers.ev; }
	const Roster &roster() const { return peers.roster; }	// who is where, as it has it
	int32_t guest_on(int32_t x) const { return graph.guest_on(x); }	// ... the shard it takes node x to be on, off its home (-1: none)
	// the bytes of the values it holds whole, of what comes in pieces, and of what waits to be written to its logs
	uint64_t held_bytes() const;
	// ... the steps of which a value waits to be written, of all its logs
	int steps_unwritten() const
	{
		int out = 0;
		for (const auto &[id, log] : logs.all())
			out += log.steps_unwritten(INT32_MAX);
		return out;
	}
	// ... whether a lane's next step waits for the storage alone
	bool held_back(int k) const
	{
		const std::optional<Run> &run = lanes_[(size_t)k].run;
		return run && run->work.kv.cache != NONE && !run->work.kv.step && run->work.kv.held_back == run->work.kv.cache + 1;
	}
	// What a node holds of the protocol's at most, item by item, as a node's budget counts it (planning/budget.h), of
	// all its lanes (Terms::lanes), each with room of its own, so that no request drops a value or waits for another's.
	// Each part says its own most, beside what it keeps; here they are added up. They follow from the layout, the
	// group's terms, the timetable, a step's most tokens, the bytes a token of each kind of value is and the largest
	// checkpoint's, not from a model: the planning gives the model's
	struct HeldMost {
		RequestValues values;		// the requests' values, kept, in flight and not yet written (request_values_most)
		uint64_t checkpoints = 0;	// the checkpoints in memory (checkpoints_held_most)
		// What it makes for others (Give::made_most, of each lane), what it reads of its storage for them
		// (WeightsExchange::read_most, LogsExchange::read_most), and what waits for its link up
		// (Uplink::outbox_most), a window of each node that asks it a step's values at once: its stage's other P - 1
		// and the next stage's P, and a puller of its weights or a checkpoint. (A piece that waits shares its value's
		// bytes: the window's bytes are reckoned for the values no longer held otherwise, which stay until their
		// last piece left)
		uint64_t serving = 0;
		// Its tables. Those that grow with the nodes: what it heard of each and the coordinators among them (Peers), the
		// graph's. And what others asked it and wait for (Give::awaited_most), and the pieces it
		// gave in a timeout (Uplink::gave_most)
		uint64_t tables = 0;
		// What it pulls into its storage: the ranges on their way and not yet written (Residence::held_most). As much
		// while its shard's weights load as while it runs: a load takes the storage, and what comes waits then
		uint64_t pulled = 0;
	};
	static HeldMost held_most(const Layout &layout, const Terms &t, const Timing &times, int tokens, const ValueBytes &b, uint64_t checkpoint);
	std::string waits() const;	// what it waits for, on a line: by lane, its KV cache and step, what it asks and of whom it asked

private:
	NodeNetwork &net;
	ComputeSide &cmp;
	NodeStorage &store;
	Graph graph;
	Peers peers;		// what it heard of the others, and who is where
	Uplink up;		// its link up: what waits to leave, in what order, and what left
	Counts counts_;
	uint64_t now = 0;
	Self self_;		// what it says of itself, as of its last settle
	Sender sender;		// what it sends: each datagram's header, its stamp, the bytes to the network

	// ---- values on their way. One of a request is in the tables of the request's run, one of a shard's weights in the
	// process's: where a value goes follows from its name, and what is of no request here has nowhere to go
	// ---- the process's (its life: Evidence::life)
	Residence res;			// its shard, that shard's weights, and what its storage holds
	CheckpointsFound checkpoints_found;	// its storage's as the process started, of no run of this process yet
	Logs logs;				// the requests' logs in its storage
	// the ranges of the weights or the tables it pulls (Residence::lacked), asked of others (in); the ranges its storage
	// holds, asked by others (out), and those read of it for them (reads)
	WeightsExchange weights;
	LogsExchange logs_exchange;	// the values of its logs, read for others
	uint32_t run_counter = 0, version_counter = 0;
	// the coordinator's role, while it holds it
	std::optional<Coordinator> coordinator_;

	// ---- its lanes (protocol/serving/run.h), and what it takes and gives of each lane's run
	// (protocol/serving/run_exchange.h)
	const Host host_;		// the node as its lanes read it
	std::vector<Lane> lanes_;
	std::vector<std::optional<RunExchange>> exchanges_;	// by lane: of its run
	RunExchange &exchange(const Lane &l) { return *exchanges_[(size_t)l.k]; }
	const RunExchange &exchange(const Lane &l) const { return *exchanges_[(size_t)l.k]; }

	// ---- the process
	bool hear(Datagram &&d);	// (whether a datagram is to go back for the roster: Roster::heard)
	void hear_requester(const Section &s);	// what a requester says of its request, whatever lane it is in
	void ask_about_itself(int32_t x);		// x asked of itself: what it says comes back (the coordinator's: its poll)
	void meet(bool period);
	void tell_ago(int32_t x);	// how long ago each node was alive, told to the node being met or that meets this one
	void hear_stage();	// a poll period's: how far the nodes of its stage say their logs are put, read anew
	Self make_self() const;
	void settle();
	bool next();			// one action taken: the process's, then each lane's
	void tell(Lane &l, const Told &t);	// joined: a run ends, and one begins
	void hear_told(Lane &l, const Told &t);	// ... as another says it
	void drop_kv_caches();
	void retain();
	bool spare() const;
	Lane *lane_of_run(uint32_t run_no);	// (none: the run is over)
	// The lane of the run a compute side's answer is of, by its ticket, if the answer is of the node's state still: its
	// shard's weights loaded as they were and the run not over (run); the run's KV cache that very one (kv_cache); the
	// step it computes that very step (step). The one place an answer is judged by what it was asked in
	enum class Of : uint8_t { run, kv_cache, step };
	Lane *lane_of(const Ticket &t, Of of);
	// ---- the inputs, each where what it brings belongs
	void message(int from, std::vector<char> &&bytes);
	void tick();
	void loaded(uint32_t load_epoch, bool ok);
	Lane *lane_of(const CheckpointId &c);	// ... the run the checkpoint is of
	int lane_of(const RequestId &r) const;	// a lane with a run of the request (-1: none)
	bool on_shard() const { return !coordinator_ && res.shard >= 0; }
	int stage() const { return layout.stage(res.shard); }
	uint64_t period_at = 0, meet_at = 0;	// since when its poll period runs, and its meeting period
	void fill_vacancy();		// a meeting period's: it goes to a shard with no node on it, if it is the one to go
	Peers::Mates mates;		// who is with it on its shard, as of the last meeting period (none: not looked at yet)
	int32_t left_on = -1;		// (spared_by)
	void leave(int32_t to);		// its shard, for another

	// ---- a request's run in a lane (protocol/serving/run.h), where it meets what is the node's
	Here here() const { return Here{ now, res.shard, role() }; }	// the node's own place, as it is now
	Sources sources() const
	{
		const Here h = here();
		return Sources{ id, layout, terms, switches, times, verify, graph, peers, net, h, h.now };
	}
	Outside outside(const Lane &l) const { return exchange(l).outside(here()); }	// what the lane is given of the node, as it is now

	// ---- what it lacks and takes of others (protocol/exchange/asking.h; of whom: protocol/exchange/sources.h), and
	// what others ask of it (protocol/exchange/giving.h). Who owns values here, in the order they ask: the process's
	// weights and its logs (which ask for nothing); then those of a request's: each lane's run, and the request the
	// coordinator takes in
	template <class Self, class F> void request_owners(this Self &self, F &&f)
	{
		for (auto &l : self.lanes_)
			if (l.run)
				f(self.exchange(l));
		if (self.coordinator_ && self.coordinator_->intake)
			f(*self.coordinator_->intake);
	}
	template <class Self, class F> void owners(this Self &self, F &&f)
	{
		f(self.weights);
		f(self.logs_exchange);
		self.request_owners(f);
	}
	void ask();
	bool take(const Piece &p, int32_t from, const Life &life);	// whether it is to settle for it (life: the sender's then)
	Giving giving() { return Giving{ id, layout, switches, times, verify, peers.ev, up, net, now }; }
	void answer(const Datagram &d);
	Owner *asked_of(const Name &n, Class of);	// the owner a name is asked of, wanted for that (none: none here)
	void tell_no_more(const std::set<int32_t> &askers, int lane);
	void drain();			// what waits for its link up: as much as it takes by the next tick

	// ---- the coordinator's role (protocol/coordinator/coordinator.h), where it meets the node while it holds it
	void decide();			// its decisions, once a poll period: they walk every node's record
	void admit();
	std::vector<const Told *> lanes_told() const;	// what each lane is told
};

}	// namespace protocol
