// A node (spec/2-decisions/): one loop that reconciles. What comes in
// goes to one place: what it is told is joined, what a node says of itself replaces what it said before (by its
// echo), a value is put where it is missing. Then, from its state, the node does what it can now (settle: the spec's
// actions, in order) and asks for what it lacks. It keeps no sessions: no one is waited for by name, nothing is
// acknowledged; a question leaves no trace on the node asked but what it is asked to make, what waits for its link up
// and, where asks are kept, the ask for what it is to have. A value still missing is asked again: of a node that holds
// it while one is known, else of each that may in its turn.
//
// Its state is nested by how long it lives: the process (its shard, what it loaded, what its storage holds, what it heard
// of the others, the requests' headers and logs, the coordinator's role); its lane, told of one request at a time; a
// request's run in it (its values, what it asks and gives of it), from its admission until its every token is in the
// storage; the KV
// of the others, the requests' headers and logs); its lane, in which it computes one request at a
// cache and the step computed from it. When an outer one changes, the inner is made anew, not emptied
// piece by piece. The compute side's answers carry the load epoch, the run and the KV cache's version they were asked in:
// one of an earlier is not taken, so whatever lets a KV cache go may cut a step short at any time.
//
// What moves the node to another shard is of the process, by what a node of its shard answered and
// nothing of the lane's (spare), and lets the lane's KV cache go at once.
//
// It holds the coordinator's role itself (TakeOver, StepDown), for every request and between them: then it serves no
// shard, asks every node in turn and admits requests into the lane; everything the coordinator keeps
// is in what every node is told, so the next one in the order takes over with no handover. Its storage is the device's
// all the while: what it holds is given to who asks, and what it is to hold and does not is pulled, as under no role.
// Its storage is the device's, whatever the node does: what it holds is given to who asks, and what it is to hold and
// does not is pulled.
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
	// its storage holds these shards' weights and these stages' tables
	void start(uint64_t t, Life life, const std::set<int> &stored, const std::set<int> &tables);
	// One input: a datagram came; it is time (its tick, at least every tick_ns(); or its link up is to
	// be given more, at link_free_at()); its compute side answers; its storage answers
	void input(uint64_t t, Arrived &&in);
	void input(uint64_t t, const Due &in);
	void input(uint64_t t, Computed &&in);
	void input(uint64_t t, Stored &&in);
	uint64_t tick_ns() const { return times.tick; }
	// Its link up: when it is to be called for it before its next tick (0: not before). What waits there that no step
	// waits for (a shard's weights, a stage's tables) is handed to the link only as it comes free, so who drives the
	// node calls it then, Timing::late after at most (Uplink::wanted_at); that call makes nothing else go on
	uint64_t link_free_at() const { return up.wanted_at(); }

	// ---- what it is, as the simulation reads it: of itself; and of its lane
	const Self &self() const { return self_; }
	int32_t shard() const { return res.shard; }
	bool shard_loaded() const { return res.ready(); }
	const Told &told() const { return lane_.told; }
	const LaneRecord &record() const { return lane_.rec; }
	uint32_t run_no() const { return lane_.run ? lane_.run->id.no : 0; }	// 0: none
	// ... whether its memory has a value of the lane's request, whole
	bool has(const Name &n) const { return lane_.has(n); }
	// ... a request's log at a stage in its storage, as its list says (null: none); how far the lane's log is put
	const Log *log(const LogId &id) const { return logs.find(id); }
	LogTo log_to() const { return lane_.log_to(); }
	// the node on whose word it left the shard it was on last (-1: it left none)
	int32_t spared_by() const { return left_on; }
	// What it did: the steps its storage held back (steps_unwritten_most), the requests it admitted, the
	// shards it left for another, the coordinator's role taken over; datagrams in and out, the bytes out; the pieces that
	// What it did: the steps its storage held back (steps_unwritten_most), the shards it left for another; datagrams in and out, the bytes out; the pieces that
	// came, and of them those of what it held or no longer asked. Each named once, in NODE_COUNTS; each() gives every one
	// with its name
#define NODE_COUNTS(X) \
	X(steps_held_back) X(admissions) X(moves) X(take_overs) X(datagrams_in) X(datagrams_out) X(bytes_out) X(pieces_in) X(pieces_unused)
	X(steps_held_back) X(moves) X(datagrams_in) X(datagrams_out) X(bytes_out) X(pieces_in) X(pieces_unused)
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
	// the bytes of the values it holds whole, of what comes in pieces, and of what waits to be written to its logs; and of
	// the request its lane computes, as its header has it (Headers::held_bytes)
	uint64_t held_bytes() const;
	// ... the steps of which a value waits to be written, of all its logs
	int steps_unwritten() const
	{
		int out = 0;
		for (const auto &[id, log] : logs.all())
			out += log.steps_unwritten(INT32_MAX);
		return out;
	}
	// ... whether the lane's next step waits for the storage alone
	bool held_back() const
	{
		const std::optional<Run> &run = lane_.run;
		return run && run->kv.cache != NONE && !run->kv.step && run->kv.held_back == run->kv.cache + 1;
	}
	// What a node holds of the protocol's at most, item by item, as a node's budget counts it (planning/budget.h).
	// Each part says its own most, beside what it keeps; here they are added up. They follow from the layout, the
	// group's terms, the timetable, a step's most tokens and the bytes a token of each kind of value is, not from a
	// model: the planning gives the model's
	struct HeldMost {
		RequestValues values;		// the request's values, kept, in flight and not yet written (request_values_most)
		// What it makes for others (Give::made_most), what it reads of its storage for them
		// (WeightsExchange::read_most, LogsExchange::read_most), and what waits for its link up
		// (Uplink::outbox_most), a window of each node that asks it a step's values at once: its stage's other P - 1
		// and the next stage's P, and a puller of its weights. (A piece that waits shares its value's
		// bytes: the window's bytes are reckoned for the values no longer held otherwise, which stay until their
		// last piece left)
		uint64_t serving = 0;
		// Its tables. Those that grow with the nodes: what it heard of each (Peers), the
		// graph's. And what others asked it and wait for (Give::awaited_most), the pieces it gave in a timeout
		// (Uplink::gave_most), and the requests' headers (Headers::held_most: of the requesters it hears)
		uint64_t tables = 0;
		// What it pulls into its storage: the ranges on their way and not yet written (Residence::held_most). As much
		// while its shard's weights load as while it runs: a load takes the storage, and what comes waits then
		uint64_t pulled = 0;
	};
	static HeldMost held_most(const Layout &layout, const Terms &t, const Timing &times, int tokens, const ValueBytes &b);
	std::string waits() const;	// what it waits for, on a line: its KV cache and step, what it asks and of whom it asked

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
	int32_t news_ = -1;	// the requester it speaks of to everyone this poll period (Headers::news; -1: none)

	// ---- values on their way. One of a request is in the tables of the request's run, one of a shard's weights in the
	// process's: where a value goes follows from its name, and what is of no request here has nowhere to go
	// ---- the process's (its life: Evidence::life)
	Residence res;			// its shard, that shard's weights, and what its storage holds
	Logs logs;				// the requests' logs in its storage
	Headers headers;			// the requests' headers, the storage's too
	// the ranges of the weights or the tables it pulls (Residence::lacked), asked of others (in); the ranges its storage
	// holds, asked by others (out), and those read of it for them (reads)
	WeightsExchange weights;
	LogsExchange logs_exchange;	// the values of its logs and headers, read for others; the tokens its headers lack
	uint32_t run_counter = 0, version_counter = 0;

	// ---- its lane (protocol/serving/run.h), and what it takes and gives of the lane's run
	// (protocol/serving/run_exchange.h)
	const Host host_;		// the node as its lane reads it
	Lane lane_;
	std::optional<RunExchange> exchange_;	// (while there is a run)

	// ---- the process
	bool hear(Datagram &&d);	// (whether a datagram is to go back for the roster: Roster::heard)
	void hear_requester(const Told &t);	// what a requester says of its request, in the lane or not
	void ask_about_itself(int32_t x);		// x asked of itself: what it says comes back
	void meet(bool period);
	void tell_ago(int32_t x);	// how long ago each node was alive, told to the node being met or that meets this one
	Self make_self() const;
	void speak_of(int32_t to, Datagram &d);		// the requests
	void list_itself();
	struct Listed {			// what its entry in the roster follows from
		Life life;
		int32_t shard;
		uint64_t stored, logs;	// Residence::stored_changes, Logs::changes
		bool operator==(const Listed &) const = default;
	};
	std::optional<Listed> listed_;	// ... as it is written (none: not yet)
	void settle();
	bool next();			// one action taken: the process's, then the lane's
	void tell(const Told &t);	// joined, by its headers and its lane: a run ends, and one begins
	void hear_told(const Told &t);	// ... as another says it
	void drop_kv_cache();
	void retain();
	bool spare() const;
	bool runs(uint32_t run_no) const { return lane_.run && lane_.run->id.no == run_no; }	// (false: the run is over)
	// Whether a compute side's answer, by its ticket, is of the node's state still: its
	// shard's weights loaded as they were and the run not over (run); the run's KV cache that very one (kv_cache); the
	// step it computes that very step (step). The one place an answer is judged by what it was asked in
	enum class Of : uint8_t { run, kv_cache, step };
	bool stands(const Ticket &t, Of of) const;
	// ---- the inputs, each where what it brings belongs
	void message(int from, std::vector<char> &&bytes);
	void tick();
	void loaded(uint32_t load_epoch, bool ok);
	bool on_shard() const { return res.shard >= 0; }
	int stage() const { return layout.stage(res.shard); }
	uint64_t period_at = 0, meet_at = 0;	// since when its poll period runs, and its meeting period
	void fill_vacancy();		// a meeting period's: it goes to a shard with no node on it, if it is the one to go
	Peers::Mates mates;		// who is with it on its shard, as of the last meeting period (none: not looked at yet)
	int32_t left_on = -1;		// (spared_by)
	void leave(int32_t to);		// its shard, for another

	// ---- the lane's run (protocol/serving/run.h), where it meets what is the node's
	Here here() const { return Here{ now, res.shard }; }	// the node's own place, as it is now
	Sources sources() const
	{
		const Here h = here();
		std::vector<const Fetch *> asks{ &weights.in, &logs_exchange.in };
		request_owners([&](const Owner &o) { asks.push_back(&o.in); });
		return Sources{ id, layout, terms, switches, times, verify, graph, peers, net, h, h.now, std::move(asks) };
	}

	// ---- what it lacks and takes of others (protocol/exchange/asking.h; of whom: protocol/exchange/sources.h), and
	// what others ask of it (protocol/exchange/giving.h). Who owns values here: the process's weights and its logs with
	// the headers; and those of a request's: the lane's run, and the request the coordinator takes in
	template <class Self, class F> void request_owners(this Self &self, F &&f)
	{
		if (self.exchange_)
			f(*self.exchange_);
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
	Giving giving() { return Giving{ id, switches, times, verify, peers.ev, up, net, now }; }
	void answer(const Datagram &d);
	Owner *asked_of(const Name &n, Class of);	// the owner a name is asked of, wanted for that (none: none here)
	void tell_no_more(const std::set<int32_t> &askers);
	void drain();			// what waits for its link up: as much as it takes by the next tick

	// ---- the coordinator's role (protocol/coordinator/coordinator.h), where it meets the node while it holds it
	void decide();			// its decisions, once a poll period: they walk every node's record
	void admit();
};

}	// namespace protocol
