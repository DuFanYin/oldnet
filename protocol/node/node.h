// A node (spec/2-decisions/): one loop that reconciles. Each input goes to the one unit that keeps what it tells; then,
// from its state, the node does what it can now (settle) and asks for what it lacks. Its state: every unit's, nested by
// lifetime.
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
#include "protocol/optimize/kept_asks.h"
#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/io/compute.h"
#include "protocol/io/network.h"
#include "protocol/io/storage.h"
#include "protocol/base/layout.h"
#include "protocol/node/state.h"
#include "protocol/evidence/peers.h"
#include "protocol/evidence/vacancies.h"
#include "protocol/base/request_steps.h"
#include "protocol/serving/residence.h"
#include "protocol/serving/run.h"
#include "protocol/serving/jobs.h"
#include "protocol/serving/told.h"
#include "protocol/base/settings.h"
#include "protocol/transport/uplink.h"
#include "protocol/serving/values.h"

namespace protocol {

// ---- what drives a node (Node::input)
// One input at a time, each with the device's time: a datagram arrived (Arrived); it is time (Due); its compute side
// answers (Computed); its storage answers (Stored). Nothing else comes in.
//
// Due: the node's tick (at least every Node::tick_ns), or its uplink can be given more (Node::link_free_at).
struct Due {
	enum class Of : uint8_t { tick, link } of = Of::tick;
};

// What comes in goes to one place: what it hears of the requests is joined, what a node says of itself replaces what it
// said before (by its echo), a value is put where it is missing. Then, from its state, the node does what it can now
// (settle: the spec's actions, in order) and asks for what it lacks. It keeps no sessions: no one is waited for by
// name, nothing is acknowledged; a question leaves no trace on the node asked but what it is asked to make, what waits
// for its uplink and, where asks are kept, the ask for what it is to have. A value still missing is asked again: of a
// node that holds it while one is known, else of each that may in its turn.
//
// Its state is nested by how long it lives: the process (its shard, what it loaded, what its storage holds, what it
// heard of the others, the requests' headers and logs); its lane, in which it computes one request at a time, the first
// of those it has to compute (Headers::first); a request's run in it (its values, what it asks and gives of it), until
// another is the first, or it is over; the KV cache and the step computed from it. When an outer one changes, the inner
// is made anew, not emptied piece by piece. The compute side's answers carry the load epoch, the run and the KV cache's
// version they were asked in: one of an earlier is not taken, so whatever lets a KV cache go may cut a step short at
// any time.
//
// What moves the node to another shard is of the process, by what a node of its shard answered and nothing of the
// lane's (shard_to_fill), and lets the lane's KV cache go at once.
//
// No node decides for another. A request is taken by whichever nodes its requester comes to, and handed on; its place
// among the others is in its name, and which one to compute each node says by its own headers.
//
// Its storage is the device's, whatever the node does: what it holds is given to who asks, and what it is to hold and
// does not is pulled.
class Node {
public:
	// l, m: the group's layout and the model's shape on it, as whoever deploys the group has them
	Node(const Layout &l, const ModelShape &m, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st);
	Node(const Node &) = delete;
	Node &operator=(const Node &) = delete;
	// what stays the same as long as it lives; by their own names below, for whoever watches a node
	const Env env;
	const Layout &layout;
	const Terms &terms;	// the group's
	const Switches switches;
	const Timing &times;
	const uint32_t group;	// the group's identity: what its datagrams begin with
	const bool verify;	// cached results are recomputed each time and compared (Settings::verify)
	const int id;

	// ---- what drives it. Each comes with the device's time t.
	// The process starts, in its life (Life: its storage's incarnation, one more than the last, and a draw of its
	// own); its storage holds these shards' weights and these stages' tables.
	void start(uint64_t t, Life life, const std::set<int> &stored, const std::set<int> &tables);
	void input(uint64_t t, Arrived &&in);
	void input(uint64_t t, const Due &in);
	void input(uint64_t t, Computed &&in);
	void input(uint64_t t, Stored &&in);
	uint64_t tick_ns() const { return times.tick; }
	// When the node is to be given a Due for its uplink, before its next tick (0: not before). What waits there is
	// handed to the link only as the link comes free, so the driver calls the node then, at most Timing::late after
	// (Uplink::wanted_at); that call does nothing else.
	uint64_t link_free_at() const { return up.wanted_at(); }

	// ---- what it is, as whoever runs it reads it. Its state as one value, to be held against the one before
	// (protocol/node/state.h); then the same and more by parts: of itself, and of its lane
	NodeState state() const;
	const Self &self() const { return self_; }
	int32_t shard() const { return res.shard(); }
	bool shard_loaded() const { return res.ready(); }
	// the one its lane computes (none: it computes none)
	const RequestId &request() const { return lane_.request(); }
	const Headers &requests() const { return headers; }	// ... and the headers of all it heard of
	const LaneRecord &record() const { return lane_.record(); }
	uint32_t run_no() const { return lane_.run() ? lane_.run()->id.no : 0; }	// 0: none
	// ... whether its memory has a value of the lane's request, whole
	bool has(const Name &n) const { return lane_.has(n); }
	// ... a request's log at a stage in its storage, as its list says (null: none); how far the lane's log is put
	const Log *log(const LogId &id) const { return logs.find(id); }
	LogTo log_to() const { return lane_.log_to(); }
	// the node on whose word it left the shard it was on last (-1: it left none)
	int32_t spared_by() const { return left_on; }
	// What it did: the steps its storage held back (steps_unwritten_most), the shards it left for another;
	// datagrams in and out, the bytes out; the pieces that came, and of them those of what it held or no longer
	// asked; what asking a value of one node after another cost (Fetch::Copies); the words it said that are an
	// optimization's (optimization_words: with none attached it says none). Each named once, in NODE_COUNTS; each() gives
	// every one with its name
#define NODE_COUNTS(X) \
	X(steps_held_back) X(moves) X(datagrams_in) X(datagrams_out) X(bytes_out) X(pieces_in) X(pieces_unused) \
	X(asks_moved) X(pieces_owed) X(pieces_again) X(pieces_again_other) X(optimization_words) X(kept_ask_words) X(parity_words)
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
	Counts counts() const
	{
		Counts c = counts_;
		c.steps_held_back = lane_.steps_held_back();
		const Fetch::Copies copies = asker_.copies();
		c.asks_moved = copies.moved, c.pieces_owed = copies.owed, c.pieces_again = copies.again, c.pieces_again_other = copies.again_other;
		return c;
	}
	// how many nodes may still give it what takes a slot of its link down (Slots::taken)
	int slots_taken() const { return asker_.slots_taken(now); }
	const Evidence &evidence() const { return peers.ev; }
	const Roster &roster() const { return peers.roster; }	// who is where, as it has it
	// who is known alive and since when, and who is taken as gone, as it has it of all that heard them
	const Hearsay &hearsay() const { return peers.hearsay; }
	// ... the shard it takes node x to be on, off its home (-1: none)
	int32_t guest_on(int32_t x) const { return peers.placement.guest_on(x); }
	// the bytes of the values it holds whole, of what comes in pieces, and of what waits to be written to its logs;
	// and of the request its lane computes, as its header has it (Headers::held_bytes)
	uint64_t held_bytes() const;
	// ... how many names it asks for; and the most its budget counts (Asker::names_most)
	size_t names_asked() const { return asker_.names_asked(); }
	static uint64_t names_asked_most(const Layout &layout, const Terms &t, int tokens) { return Asker::names_most(layout, t, tokens); }
	// ... the steps of which a value waits to be written, of all its logs
	int steps_unwritten() const { return logs.steps_unwritten(); }
	// ... whether the lane's next step waits for the storage alone
	bool held_back() const { return lane_.held_back(); }
	// Memory budget: the most a node holds of the protocol's, item by item (planning/budget.h). Each unit states
	// its own bound beside what it keeps; here they are added up. They follow from the layout, the group's terms,
	// the timing, the most tokens of a step and the bytes per token of each kind of value, not from a model: the
	// planning gives the model's.
	struct HeldMost {
		// the request's values, kept, in flight and not yet written (request_values_most)
		RequestValues values;
		// What it makes for others (Give::made_most), what it reads from its storage for them
		// (Holdings::read_most), and what waits for its uplink (Uplink::outbox_most), a window of each node that
		// asks it a step's values at once: its stage's other P - 1 and the next stage's P, and a puller of its
		// weights. (A piece that waits shares its value's bytes: the window's bytes are reckoned for the values
		// no longer held otherwise, which stay until their last piece left)
		uint64_t serving = 0;
		// Its tables. Those that grow with the nodes: what it heard of each (Peers), where each is (Placement),
		// how far each one's log of the request is (Far), whom it last spoke of a request to (Told). What it asks
		// for, name by name (Asker, LeftAsks). And what others asked it and wait for (Give, KeptAsks), the pieces it gave in a timeout (Uplink::gave_most),
		// and the requests' headers (Headers::held_most: of the requesters it hears)
		uint64_t tables = 0;
		// What it pulls into its storage: the ranges on their way and not yet written (Residence::held_most).
		// As much while its shard's weights load as while it runs: a load takes the storage, and what comes
		// waits then
		uint64_t pulled = 0;
	};
	static HeldMost held_most(const Layout &layout, const Terms &t, const Timing &times, int tokens, const ValueBytes &b);
	// what it waits for, on a line: its KV cache and step, what it asks and of whom it asked
	std::string waits() const;

private:
	NodeNetwork &net;
	ComputeSide &cmp;
	NodeStorage &store;
	// The change list: what changed since it last settled, recorded by whoever changes it, taken in settle and
	// nowhere else
	Changes changes_;
	const Verifier verifier_;	// Settings::verify
	Peers peers;		// what it heard of the others, and who is where
	Uplink up;		// its uplink: what waits to leave, in what order, and what left
	Counts counts_;
	uint64_t now = 0;
	Self self_;		// what it says of itself, as of its last settle

	// ---- the process's (its life: Evidence::life)
	Residence res;			// its shard, that shard's weights, and what its storage holds
	Logs logs;				// the requests' logs in its storage
	Headers headers;			// the requests' headers, the storage's too
	Told told_;				// what it has said of the requests, and to whom

	// ---- its lane (protocol/serving/run.h), and the two sides of the exchange (protocol/exchange/): what the node
	// lacks and takes of others, and what others ask of it
	Lane lane_;
	std::optional<Jobs> jobs_;		// what the run makes for who asks (while there is a run)
	Holdings holdings_;			// where what others ask for is on it, and what is read for them
	Giver giver_;				// what others ask of it: answered, kept, given
	Asker asker_;				// what it lacks: asked for, and taken as it comes
	// the optimizations attached to them: asks kept (Switches::asks_kept), those left with it and those it leaves
	std::optional<KeptAsks> kept_asks_;
	std::optional<LeftAsks> left_asks_;

	// ---- what it hears and says (talk.cpp)
	void message(int from, std::vector<char> &&bytes);
	bool hear(Datagram &&d);	// true: a datagram is to go back for the roster (Roster::heard)
	Datagram head(int32_t to, size_t most);
	uint64_t send(int32_t to, Datagram &&d);
	uint64_t optimization_words(const Datagram &d) const;
	void send_piece(int32_t to, const Piece &piece);
	void ask_about_itself(int32_t x);		// x asked of itself: what it says comes back
	void meet(bool period);
	// how long ago each node was alive, told to the node being met or that meets this one
	void tell_ago(int32_t x);
	Self make_self() const;
	void speak_of(int32_t to, Datagram &d);		// the requests
	void list_itself();
	struct Listed {			// what its entry in the roster follows from
		Life life;
		int32_t shard;
		uint64_t stored, logs;	// Residence::stored_changes, Logs::changes
		bool operator==(const Listed &) const = default;
	};
	OnChange<Listed> listed_;	// ... as it is written
	void say(Asks &&asks);		// what it asks of others
	void answer(const Datagram &d);	// what others ask of it (protocol/exchange/giving.h), answered
	void tell_no_more(const std::set<int32_t> &askers);
	void drain();			// what waits for its uplink: as much as it takes by the next tick

	// ---- its loop (node.cpp)
	void settle();
	bool next();			// true: one action was taken; the process's first, then the lane's
	bool choose();			// the request its lane computes; true: a run ended or one began
	bool is_there(int32_t x) const { return layout.is_node(x) && !peers.hearsay.gone(x, now); }
	void drop_kv_cache();
	void retain();
	// false: that run is over
	bool runs(uint32_t run_no) const { return lane_.run() && lane_.run()->id.no == run_no; }
	// Whether a compute side's answer, by its ticket, is of the node's state still: its shard's weights loaded as
	// they were and the run not over (run); the run's KV cache that very one (kv_cache); the step it computes that
	// very step (step). The one place an answer is judged by what it was asked in
	enum class Of : uint8_t { run, kv_cache, step };
	bool stands(const Ticket &t, Of of) const;
	void tick();
	// a value a log of its storage holds could not be read: it starts again, emptied
	void storage_failed();
	void loaded(uint32_t load_epoch, bool ok);
	bool on_shard() const { return res.shard() >= 0; }
	int stage() const { return layout.stage(res.shard()); }
	uint64_t period_at = 0, meet_at = 0;	// since when its poll period runs, and its meeting period
	// a meeting period's, and when the word it waits for is heard: it goes to a shard with no node on it, if it is the
	// one to go
	void fill_vacancy();
	// who is with it on its shard, as last looked at (none: not yet); the vacant shard it is matched to, and since when
	Mates mates;
	Matched matched;
	int32_t left_on = -1;		// (spared_by)
	void leave(int32_t to);		// its shard, for another
};

}	// namespace protocol
