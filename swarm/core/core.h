// The protocol core (the design notes, sections 7 and 15): every rule of the distributed
// layer, for one node. Single-threaded and deterministic: it does no I/O, reads no clock and computes
// nothing of the model. Events come in as calls (each with the time), effects go out through Io. The
// drill (swarm/drill/) drives hundreds of them with a made-up network, made-up compute and virtual
// time; the runtime (swarm/runtime/) drives one per process with real ones.
//
// The whole of it: one data rule (a value is asked for by name, and taken from anyone who has it),
// two decisions (fill a seat no node is on; start a conversation over when a seat's state chain
// is broken), one place that makes them (the conversation's client, client.h), one time that judges
// a fault (Settings::gone_ms). A node does six things:
//   R1 it is always on a seat (its home seat when its memory is empty; another only when assigned)
//   R2 ready, holding a conversation's state after step i - 1 and having step i's input, it computes
//      step i; every node of a seat computes, none is first among them           (steps.cpp)
//   R3 it keeps the values it made in the last K steps                           (values.cpp)
//   R4 lacking a value for a while, it asks for it by name; asked, it gives the value or its record
//   R5 it tells its record every ask period to its neighbours, and to whoever asks (record.cpp)
//   R6 it takes a greater round of a conversation, starting from the empty state (core.cpp)
// On top, layers that can each be left out: pushing what was computed to those who will need it
// (push.cpp), the whole state given to a node of the same seat that lacks it (steps.cpp), asking
// through a third node (relay.cpp), the checks of an assignment (record.cpp), saves (saves.cpp).
//
// Safety needs none of this: a value's name decides its bits, and the compute side takes a step's
// input only on the state before it. Whatever the rules do wrong costs time, never a wrong token.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "swarm/core/layout.h"
#include "swarm/core/msg.h"

// a step for the compute side
struct Job {
	uint32_t conv = 0;
	uint32_t gen = 0;		// of the conversation's state here: what comes back carries it
	int32_t step = 0;
	int32_t pos = 0;		// the position the step starts at: the state's
	int T = 0;			// its tokens
	std::vector<int32_t> tokens;
	std::vector<char> hidden;	// from the group before (none for group 0)
	bool final = true;		// the head runs (a prompt's last segment, a generated token's step)
};

// what a step gave
struct Done {
	std::vector<char> hidden;	// for the next group (the last group: none)
	bool has_token = false;		// the last group, a step whose head runs: the step's token
	int32_t token = NO_TOKEN;
};

// What the core asks of the network. Endpoints 0 .. N - 1 are nodes, the others clients. Nothing
// sent is sure to arrive: the core asks again for whatever it lacks (R4).
struct Net {
	virtual ~Net() = default;
	// in order per peer, and not lost while the connection to it lasts (TCP); what it holds when
	// the connection breaks is lost (a connect that fails, a peer that restarts, a path broken for
	// longer than the connection's timeout)
	virtual void send(int to, Msg &&m) = 0;
	virtual void datagram(int to, Msg &&m) = 0;	// may be lost, doubled, late (UDP)
	virtual void multicast(Msg &&m) = 0;		// to the nodes on the seats of this node's group (UDP)
	virtual void log(const std::string &line) = 0;
};

// What the core asks of the compute side. Conversations are independent of each other: a step
// waiting at a sync does not hold up another conversation's step (the model's yielding).
//
// Its answers come later, as calls into the core, each with the epoch and (for a conversation) the
// state's generation it was asked in; the core drops those of an older epoch or generation, so the
// compute side may answer late, or answer work that has been replaced. Between load() and the
// loaded() of its epoch the core asks for no step, snapshot or restore. When the compute side
// cannot do what it was asked (the blob it is given is not a state of its seat, a step fails), it
// says so with Core::lost: the core takes it that the conversation's state is gone.
struct Compute {
	virtual ~Compute() = default;
	// one step; then Core::part_out at each sync, Core::done at its end
	virtual void compute(Job &&j) = 0;
	// A sync's parts in rank order added: the same bits on every node, whatever its state. Empty:
	// they cannot be added (their sizes differ); the core drops the other seats' and asks again.
	virtual std::vector<char> sum(uint32_t conv, int32_t step, uint32_t sync, std::vector<std::vector<char>> &&parts) = 0;
	virtual void sum_in(uint32_t conv, uint32_t gen, int32_t step, uint32_t sync, std::vector<char> &&sum) = 0;
	virtual void forget(uint32_t conv) = 0;		// its state goes, and its step being computed
	virtual void snapshot(uint32_t conv, uint32_t gen) = 0;	// asked between steps; then Core::snapshot_ready
	virtual void restore(uint32_t conv, uint32_t gen, int32_t n_past, std::vector<char> &&blob) = 0;
	// read seat's share (from >= 0: copied from that node's storage into this one's first, then
	// Core::stored) as epoch `epoch`: every state goes; then Core::loaded
	virtual void load(int seat, int from, uint32_t epoch) = 0;
};

// What the core asks of the node's storage beyond the shares: the saves of conversations' states
// (M45). They outlive the process. The defaults keep nothing.
struct Store {
	virtual ~Store() = default;
	// takes the save; false: not kept (the core does not say it holds it). A storage may write it
	// later: save_get has it meanwhile
	virtual bool save_put(uint32_t, int /*seat*/, int32_t /*step*/, std::vector<char> &&) { return false; }
	virtual bool save_get(uint32_t, int, int32_t, std::vector<char> &) { return false; }
	virtual void save_drop(uint32_t, int, int32_t) {}
};

// a save the storage holds when the process starts, with when it was put there
struct SaveHeld {
	uint32_t conv = 0;
	int32_t seat = -1, step = -1;
	uint64_t t = 0;
};

struct Io : Net, Compute, Store {};

struct Value {
	std::vector<char> data;
	int32_t pos = 0, T = 0;		// the step's position and tokens
	bool final = false;
	bool mine = false;		// computed here (a sum: this node's part of it was)
	uint64_t born = 0;		// when this node had it
	uint64_t out = 0;		// when its push left this node's link up (as this node reckons)
	std::map<int, uint64_t> sent;	// to whom it went (-1: the group, by multicast), and when it
					// should be there: it is not sent to them again before (M47)
};

struct Token {
	int32_t token = NO_TOKEN;
	bool mine = false;
	uint64_t born = 0;
	uint64_t made = 0;		// the round in which the last group is known to have done the step
};

// what another node said of a conversation (its record)
struct Peer {
	uint64_t round = 0;
	int32_t done = NO_STATE;
	bool usable = false;
};

enum Answer : uint8_t {		// of a node asked for a value it did not give, as it says itself
	NOT_YET = 1,		// it can still make it, or was never to make it
	PASSED,			// it makes such values, its state is usable and beyond that value: not kept
	NO_HOPE,		// it makes such values and has no usable state
};

// one conversation on this node
struct Conv {
	uint32_t id = 0;
	uint64_t round = 0;
	// its state on the compute side
	bool has_state = false;
	int32_t done = -1;		// the last step done (-1: the empty state)
	int32_t n_past = 0;		// the position after it
	uint32_t gen = 0;
	// the step being computed
	bool computing = false;
	int32_t step = -1, step_pos = 0, step_T = 0;
	bool step_final = false;
	std::vector<int32_t> step_tokens;
	int sync = -1;			// the sync whose parts are waited for (-1: none)
	int nsync = 0;			// the step's syncs that have their sum: the next sync's number
	int32_t told_step = -1;		// M51: the latest step a part or a sum of this group's told of, and
	int told_syncs = 0;		// how many of its syncs have their sum at the node that sent it
	// what it knows of the conversation
	bool has_req = false;
	bool too_long = false;		// its request does not fit in Settings::ctx: not taken
	Request req;
	Division div;
	int32_t M = -1, last = -1;	// the prompt's steps, the last step (-1: not known)
	// R3: what this node made in the last K steps (each sync's sum, what the group hands on);
	// what it takes and has not used yet (the next step's input, the other seats' parts)
	std::map<Name, Value> vals;
	std::map<int32_t, Token> ys;	// every token, by the step that gives it
	int32_t top = -1;		// the step the last group has done in this round, as heard
	std::map<int, Peer> peers;
	// waiting
	std::vector<Name> block;	// the values it waits for
	uint64_t t_block = 0, t_asked = 0, gap = 0;	// gap: between two askings of everyone
	std::map<Name, std::map<int, Answer>> no;	// who said no to each, and how
	bool wide = false;		// a node that makes a value it waits for said it will not: everyone
	uint64_t t_wide = 0;		// who can have it is asked (since when)
	bool stuck = false;		// a value it waits for is at a dead end
	int32_t trimmed = NO_STATE;	// how far the last group was when the values were last gone through
	uint64_t t_unusable = 0;	// when its state last became one that cannot go on
	uint64_t push_until = 0;	// asked for a value long computed: its pushes are not arriving
	// the whole state, given and asked for
	std::map<int, int> snap_for;	// who asked for it, and through which node (-1: directly)
	bool snapping = false;
	uint64_t t_snapreq = 0;
	std::map<int, uint64_t> clients;	// the clients heard of it, and when
	uint64_t last_client = 0;
	// saves (M45)
	int32_t common = -1;		// the greatest common save its clients told in this round (M48): older
					// saves go
	int32_t saving = NO_STATE;	// the step whose save the snapshot being taken is for
};

// another node's record, as far as nodes use it
struct Dir {
	int32_t seat = -1;
	bool ready = false;
	uint32_t ver = 0;
	uint32_t counter = 0;
	uint64_t heard = 0;		// the last message of any kind from it (0: none)
	uint64_t direct = 0;		// ... that came directly, not passed on by a third node (M47)
	uint64_t relayed = 0;		// when a question to it was last also sent through others (M47)
};

// the relay layer's choices, the same for nodes and clients (relay.cpp)
std::vector<int> pick_relays(std::vector<int> near, int most, uint64_t &rng);
bool relay_due(const Layout &lay, uint64_t now, uint64_t last, bool there, uint64_t &relayed);

struct Core {
	const Layout &lay;
	const Settings &set;
	const int id;
	Net &net;
	Compute &cmp;
	Store &store;
	uint64_t now = 0, started = 0;
	uint32_t inc = 1;		// this process's incarnation (a restart: + 1)
	// this node's record
	int seat = -1;
	bool ready = false;
	uint32_t ver = 0, counter = 0;
	std::set<int> stores;
	uint32_t epoch = 0;		// the compute side's: a share read starts a new one
	std::vector<Dir> dir;		// the directory: used only to decide whom to ask and tell
	std::map<uint32_t, Conv> convs;
	// the saves this node's storage holds (M45): by conversation, (seat, step) -> when put
	std::map<uint32_t, std::map<std::pair<int32_t, int32_t>, uint64_t>> saves;
	uint64_t last_said = 0, rng = 0;
	uint64_t refused = 0, moves = 0;	// assignments not taken, taken (for the drill)
	uint64_t held_most = 0, held_most_conv = 0;	// bytes of values kept: all conversations, one (for the drill)
	uint64_t held_now = 0;		// ... at the last measure
	int pre_most = 0;		// conversations whose prompt's values it had at once: computing a step of
					// a segment, or keeping a value of one (for the drill, M46)
	int via = -1;			// the node that passed on the message being handled (-1: none)
	// What this node sent of values, and how it asked for them (for measuring the settings: the
	// waits, the pushers, rule L; nothing is decided by them). A multicast counts once; bytes are
	// the messages' data.
	struct Counts {
		uint64_t pushed = 0, pushed_bytes = 0;	// values and tokens pushed
		uint64_t pushed_extra = 0, pushed_extra_bytes = 0;	// ... of them by a node that pushes only
							// because it was asked late for what it made (M47, L)
		uint64_t late = 0;			// those asks: each one that began such a time, on a node
							// that does not push by its records
		uint64_t answered = 0, answered_bytes = 0;	// values, tokens, requests given when asked
		uint64_t saves_pushed = 0, saves_pushed_bytes = 0;	// saves sent to the nodes that store
		uint64_t saves_answered = 0, saves_answered_bytes = 0;	// ... and given when asked (M45)
		uint64_t asks = 0, asks_at_once = 0;	// questions for values by name (one a node asked); of
							// the times it asked, those at once (M50, M51)
		uint64_t asked_parts = 0, asked_inputs = 0, asked_tokens = 0;	// names asked: a sync's
							// part or sum, what a group hands on, a token
		uint64_t said_no = 0;			// answers that what was asked for is not here
	} counts;

	Core(const Layout &l, int id_, Net &n, Compute &c, Store &s) : lay(l), set(l.set), id(id_), net(n), cmp(c), store(s)
	{
		dir.resize(l.N);
	}
	Core(const Layout &l, int id_, Io &io) : Core(l, id_, io, io, io) {}

	// events (from the compute side: with the epoch it was in)
	// its memory empty: incarnation counts its restarts from 1, stored: the shares its storage holds
	void start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<SaveHeld> &saved = {});
	void message(uint64_t t, Msg &&m);	// m.h.src: the sender (>= lay.N: a client)
	void tick(uint64_t t);			// at least every tick_ns()
	void part_out(uint64_t t, uint32_t ep, uint32_t conv, uint32_t gen, int32_t step, uint32_t sync,
		      std::vector<char> &&part);
	void done(uint64_t t, uint32_t ep, uint32_t conv, uint32_t gen, int32_t step, Done &&d);
	void snapshot_ready(uint64_t t, uint32_t ep, uint32_t conv, uint32_t gen, int32_t n_past,
			    std::vector<char> &&blob);
	void loaded(uint64_t t, uint32_t ep, bool ok);
	void stored(uint64_t t, int seat_);
	void lost(uint64_t t, uint32_t ep, uint32_t conv, uint32_t gen);	// the compute side lost the state
	uint64_t tick_ns() const { return lay.ns(set.tick_ms); }

	// the definitions (all of them functions of records)
	bool usable(const Conv &c) const { return ready && c.has_state && !c.stuck; }
	// M45: a node without a state gets the save of the round's start or of the common save its
	// clients told, the later; until then its record says its state is usable (else the client
	// would start over again at once)
	int32_t fetch_step(const Conv &c) const { return std::max(round_start(c.round), c.common); }
	bool fetching(const Conv &c) const { return ready && !c.has_state && fetch_step(c) >= 0; }
	bool said_usable(const Conv &c) const { return usable(c) || (fetching(c) && !c.stuck); }
	bool there(int n) const { return dir[n].heard && now - dir[n].heard <= lay.ns(set.gone_ms); }
	std::vector<int> holders(int q) const;	// the nodes the directory has ready on seat q
	std::vector<int> neighbours(int q) const;	// the nodes this node exchanges values with on seat q
	int keep_of(const Conv &c, int32_t step, int T = 1) const;	// steps a value of that step is kept

	// core.cpp
	Conv &conv(uint32_t id_, uint64_t round);
	void new_round(Conv &c, uint64_t round);
	void drop_state(Conv &c);
	Msg msg(Kind k, uint32_t conv_ = 0, uint64_t round = 0) const;
	void to(int n, Msg &&m, bool reliable);
	void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

	// record.cpp
	Record record(bool with_stores) const;
	void tell(uint16_t why, const std::vector<int> &whom, uint32_t echo = 0);
	void record_msg(const Msg &m);
	void learn(int n, int32_t seat_, bool ready_, uint32_t ver_);
	void versions_due();
	void assign_msg(const Msg &m);
	void move_to(int q, int from);

	// values.cpp
	Msg value_msg(const Conv &c, const Name &n, const Value &v) const;
	Msg token_msg(const Conv &c, int32_t step, const Token &t) const;
	Msg request_msg(const Conv &c) const;
	void value_in(Conv &c, const Msg &m);
	void request_in(Conv &c, const Msg &m);
	void shape_in(Conv &c, int32_t M, int32_t last);
	void set_token(Conv &c, int32_t step, int32_t token, uint64_t made, bool mine);
	void ask_msg(Conv &c, const Msg &m);
	std::vector<Name> wanted(const Conv &c) const;
	std::vector<int> targets(const Conv &c, const Name &n, bool wide) const;
	std::vector<int> group_holders(int g) const;
	void unblock(Conv &c);
	bool makes(int32_t seat_, const Name &n) const;
	bool beyond(const Conv &c, const Name &n) const;
	// its next step's values are older than what the nodes that made them keep, by what this node knows
	bool behind(const Conv &c) const { return c.has_state && c.done + 1 <= top(c) - keep_of(c, c.done + 1); }
	// Another hint: it has waited an ask period for what its next step needs, and the record of a
	// node of its own seat says that one is farther on in this round.
	bool lags(const Conv &c) const;
	bool dead_end(const Conv &c, const Name &n) const;
	bool made(const Conv &c, const Name &n) const;
	void wait_for(Conv &c);
	void ask(Conv &c);
	void trim(Conv &c);
	void measure();

	// steps.cpp
	void advance(Conv &c);
	void try_sum(Conv &c);
	int32_t top(const Conv &c) const;
	void tick_conv(Conv &c);
	void snapreq_msg(Conv &c, const Msg &m);
	void snapshot_msg(Conv &c, const Msg &m);
	// a whole state: its own or another node's save, or a node of its seat's (the snapshot layer)
	Save state_of(const Conv &c, int32_t upto, std::vector<char> &&blob) const;
	void take_state(Conv &c, int32_t step, Save &&s);
	// where a conversation is and what it waits for, for a node that tells of a stall
	std::string describe_wait(const Conv &c) const;

	// relay.cpp
	std::vector<int> relays(int n, int most);
	void ask_to(int n, Msg &&m);
	void answer(int n, Msg &&m, bool reliable);
	void answer_via(int n, int through, Msg &&m, bool reliable);
	void relay_msg(Msg &&m);

	// admit.cpp (M46)
	bool finished(const Conv &c) const;
	bool passed(const Conv &c) const;
	bool holds(const Conv &c) const;
	bool waits(const Conv &c) const;
	bool admitted(const Conv &c) const;
	void give_back();

	// saves.cpp (M45)
	bool save_step(const Conv &c, int32_t i) const;
	void saved(Conv &c, std::vector<char> &&blob);
	void keep_save(uint32_t conv_, int32_t q, int32_t step, std::vector<char> data);
	void drop_saves(uint32_t conv_, int32_t below);
	bool from_save(Conv &c);
	void restore_save(Conv &c, int32_t step, const std::vector<char> &data, int from);
	void save_msg(Conv &c, Msg &m);
	std::vector<int> save_holders(int32_t q) const;
	void expire_saves();

	// push.cpp
	bool pusher(const Conv &c) const;
	bool pushes_by_record(const Conv &c) const;
	void push(Conv &c, const Name &n, Value &v);
	void count_push(bool extra, size_t bytes);
	// M47: this node's link up as it reckons it, and how long values take to come
	uint64_t up_free = 0;
	void on_link(size_t bytes);
	uint64_t link_ns(uint64_t bytes) const;
	uint64_t value_bytes(const Conv &c, const Name &n) const;
	uint64_t on_the_way(const Conv &c) const;
	bool in_flight(const Value &v, int x) const;
	void gone_to(Value &v, int x);
	void push_token(Conv &c, int32_t step);
};
