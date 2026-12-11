// The protocol (the design notes, sections 7 and 15): every rule of the distributed
// system, for one node. Single-threaded and deterministic: it does no I/O, reads no clock and computes
// nothing of the model. Events come in as calls (each with the time), effects go out through Io. The
// simulation (simulation/) drives hundreds of them with a made-up network, made-up compute and virtual
// time; the runtime (runtime/) drives one per process with real ones.
//
// The whole of it: one data rule (a value is pulled by name, and taken from anyone who has it),
// two decisions (assign a node to a shard no node is on; recompute a request when a shard's state chain
// is broken), one place that makes them (the request's client, client.h), one time that judges
// a fault (Settings::gone_ms). A node does six things:
//   R1 it is always on a shard (its home shard when its memory is empty; another only when assigned)
//   R2 ready, holding a request's state after step i - 1 and having step i's input, it computes
//      step i; every node of a shard computes, none is first among them           (steps.cpp)
//   R3 it keeps the values it made for steps_kept steps                          (values.cpp)
//   R4 lacking a value for a while, it pulls it by name; pulled from, it gives the value or its record
//   R5 it tells its record every poll period to its neighbours, and to whoever asks (record.cpp)
//   R6 it takes a greater attempt of a request, starting from the attempt's start: the empty state, or the
//      checkpoint of that step (node.cpp; checkpoints.cpp, C6)
// On top, features that can each be left out: pushing what was computed to those who will need it
// (push.cpp), the whole state given to a node of the same shard that lacks it (steps.cpp), asking
// through a third node (relay.cpp), the checks of an assignment (record.cpp), checkpoints (checkpoints.cpp).
//
// Safety needs none of this: a value's name decides its bits, and the compute side takes a step's
// input only on the state before it. Whatever the rules do wrong costs time, never a wrong token.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "protocol/directory.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/pieces.h"

// a step for the compute side
struct Job {
	uint32_t req_id = 0;
	uint32_t state_version = 0;		// of the request's state here: what comes back carries it
	int32_t step = 0;
	int32_t pos = 0;		// the position the step starts at: the state's
	int T = 0;			// its tokens
	std::vector<int32_t> tokens;
	std::vector<char> hidden;	// from the stage before (none for stage 0)
	bool final = true;		// the head runs (a prompt's last chunk, a generated token's step)
	bool again = false;		// the request's next step is of as many tokens (a prompt's chunk followed
					// by one of its length, a generated token's step but the last): what the
					// compute side builds for this step it may keep, to run it again
};

// what a step gave
struct Done {
	std::vector<char> hidden;	// for the next stage (the last stage: none)
	bool has_token = false;		// the last stage, a step whose head runs: the step's token
	int32_t token = NO_TOKEN;
};

// What the protocol asks of the network. Endpoints 0 .. N - 1 are nodes, the others clients. Nothing
// sent is sure to arrive: the protocol pulls again whatever it lacks (R4).
struct Net {
	virtual ~Net() = default;
	// in order per peer, and not lost while the connection to it lasts (TCP); what it holds when
	// the connection breaks is lost (a connect that fails, a peer that restarts, a path broken for
	// longer than the connection's timeout)
	virtual void send(int to, Msg &&m) = 0;
	virtual void datagram(int to, Msg &&m) = 0;	// may be lost, doubled, late (UDP)
	virtual void multicast(Msg &&m) = 0;		// to the nodes on the shards of this node's stage (UDP)
	virtual void log(const std::string &line) = 0;
};

// What the protocol asks of the compute side. Requests are independent of each other: a step
// waiting at an all-reduce does not hold up another request's step (the model's yielding).
//
// Its answers come later, as calls into the protocol, each with the load epoch and (for a request) the
// state version it was asked in; the protocol drops those of an older load epoch or state version, so the
// compute side may answer late, or answer work that has been replaced. Between load() and the
// loaded() of its load epoch the protocol asks for no step, snapshot or restore. When the compute side
// cannot do what it was asked (the blob it is given is not a state of its shard, a step fails), it
// says so with NodeProtocol::lost: the protocol takes it that the request's state is gone.
struct Compute {
	virtual ~Compute() = default;
	// one step; then NodeProtocol::partial_out at each all-reduce, NodeProtocol::done at its end
	virtual void compute(Job &&j) = 0;
	// The all-reduce the step waits at: the stage's partial sums, in rank order and of one size (this node's own
	// among them), which the compute side adds (the same bits on every node, whatever its state), goes on with
	// and gives back (NodeProtocol::sum_made); or their sum, from a node that has it
	virtual void add(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<std::vector<char>> &&partials) = 0;
	virtual void sum_in(uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce, std::vector<char> &&sum) = 0;
	virtual void forget(uint32_t req_id) = 0;		// its state goes, and its step being computed
	virtual void snapshot(uint32_t req_id, uint32_t state_version) = 0;	// asked between steps; then NodeProtocol::snapshot_ready
	virtual void restore(uint32_t req_id, uint32_t state_version, int32_t n_past, std::vector<char> &&blob) = 0;
	// load shard (from >= 0: fetched from that node's storage into this one's first, then
	// NodeProtocol::stored) as load epoch `load_epoch`: every state goes; then NodeProtocol::loaded
	virtual void load(int shard, int from, uint32_t load_epoch) = 0;
};

// What the protocol asks of the node's storage beyond the shards: the checkpoints of requests' states
// (M45). They outlive the process. The defaults keep nothing.
// A storage that writes them later takes one while less than CHECKPOINTS_UNWRITTEN_MAX bytes wait to be
// written (the runtime's DiskStore, the simulation's): a storage slower than the checkpoints come keeps
// fewer copies, not more memory.
constexpr size_t CHECKPOINTS_UNWRITTEN_MAX = 16u << 20;
struct Store {
	virtual ~Store() = default;
	// takes the checkpoint; false: not kept (the protocol does not say it holds it). A storage may write it
	// later: a read has it meanwhile
	virtual bool checkpoint_put(uint32_t, int /*shard*/, int32_t /*step*/, std::vector<char> &&) { return false; }
	// X13: reads a checkpoint off the node's loop, so that a slow storage holds up no message and no step; the
	// node is told by NodeProtocol::checkpoint_read_done, later (never from within this call), whether it
	// could be read, and its bytes
	virtual void checkpoint_read(uint32_t, int /*shard*/, int32_t /*step*/) {}
	virtual void checkpoint_drop(uint32_t, int, int32_t) {}
	// P5: the node's incarnation, greater than its storage had (it was wiped): kept for its next start
	virtual void incarnation_kept(uint32_t) {}
};

// a checkpoint the storage holds when the process starts, with when it was put there
struct CheckpointHeld {
	uint32_t req_id = 0;
	int32_t shard = -1, step = -1;
	uint64_t t = 0;
};

struct Io : Net, Compute, Store {};

struct Value {
	std::vector<char> data;
	int32_t pos = 0, T = 0;		// the step's position and tokens
	bool final = false;
	bool again = false;		// a stage's input: the step's Job::again, handed on
	bool mine = false;		// computed here (a sum: this node's partial sum of it was)
	uint64_t born = 0;		// when this node had it
	uint64_t out = 0;		// when its push left this node's link up (as this node reckons)
	std::map<int, uint64_t> sent;	// to whom it went (-1: the stage, by multicast), and when it
					// should be there: it is not sent to them again before (M47)
};

struct Token {
	int32_t token = NO_TOKEN;
	bool mine = false;
	uint64_t born = 0;
	uint64_t made = 0;		// the attempt in which the last stage is known to have done the step
};

// what another node said of a request (its record). Kept while the directory has that record's version
// (NodeProtocol::learn): another version means the node has since moved, restarted or loaded its shard,
// and holds no state of that time; so the node's shard in the directory is the one it said this on.
struct Peer {
	uint64_t attempt = 0;
	int32_t done = NO_STATE;
	bool usable = false;
};

enum Answer : uint8_t {		// of a node that did not give a value pulled from it, as it says itself
	NOT_YET = 1,		// it can still make it, or was never to make it
	PASSED,			// it makes such values, its state is usable and beyond that value: not kept
	NO_HOPE,		// it makes such values and has no usable state
};

// one request on this node
struct RequestState {
	uint32_t id = 0;
	uint64_t attempt = 0;
	// its state on the compute side
	struct State {
		bool held = false;
		int32_t done = -1;		// the last step done (-1: the empty state)
		int32_t n_past = 0;		// the position after it
		uint32_t version = 0;
	} state;
	// the step being computed
	struct Computing {
		bool on = false;
		int32_t step = -1, pos = 0, T = 0;
		bool final = false, again = false;
		std::vector<int32_t> tokens;
		int allreduce = -1;		// the all-reduce whose partial sums are waited for (-1: none)
		int adding = -1;		// ... whose partial sums the compute side is adding
		int allreduces_done = 0;	// the step's all-reduces that have their sum: the next all-reduce's number
	} computing;
	// what it knows of the request
	struct Known {
		bool has_req = false;
		bool too_long = false;		// its request does not fit in Settings::ctx: not taken
		Request req;
		Division div;
		int32_t M = -1, last = -1;	// the prompt's steps, the last step (-1: not known)
	} known;
	// R3: what this node made in the last steps_kept steps (each all-reduce's sum, what the stage hands on);
	// what it takes and has not used yet (the next step's input, the other shards' partial sums)
	struct Kept {
		std::map<Name, Value> vals;
		std::map<int32_t, Token> ys;	// every token, by the step that gives it
		int32_t trimmed = NO_STATE;	// how far the last stage was when the values were last gone through
		uint64_t push_until = 0;	// a value computed long ago was pulled: its pushes are not arriving
	} kept;
	// where the other nodes are, as heard
	struct Heard {
		int32_t top = -1;		// the step the last stage has done in this attempt
		std::map<int, Peer> peers;	// their records, at the versions the directory has
		int32_t told_step = -1;		// M51: the latest step a partial sum or a sum of this stage's told of, and
		int told_allreduces = 0;	// how many of its all-reduces have their sum at the node that sent it
	} heard;
	// waiting for values, and pulling them (R4)
	struct Wait {
		std::vector<Name> block;	// the values it waits for
		uint64_t t_block = 0, t_pulled = 0, gap = 0;	// gap: between two pulls from everyone
		std::map<Name, std::map<int, Answer>> no;	// who said no to each, and how
		uint64_t t_no = 0;		// when that last changed: a dead end waits for the answers to settle
		bool wide = false;		// a node that makes a value it waits for said it will not: everyone
		uint64_t t_wide = 0;		// pulled from everyone who can have it (since when)
		bool stuck = false;		// a value it waits for is at a dead end
		uint64_t t_unusable = 0;	// when its state last became one that cannot go on
	} wait;
	// the whole state, given and asked for (state transfer)
	struct Transfer {
		std::map<int, int> asked_by;	// who asked for it, and through which node (-1: directly)
		bool snapping = false;		// a snapshot is being taken (for them, or for a checkpoint)
		uint64_t t_asked = 0;		// when this node last asked the nodes of its shard for theirs
	} transfer;
	// its clients
	struct Clients {
		std::map<int, uint64_t> heard;	// the clients heard of it, and when
		uint64_t last = 0;		// when a client's message about it last got to this node, itself or
						// through other nodes
	} clients;
	// checkpoints (M45, checkpoints.cpp)
	struct Checkpoints {
		int32_t common = -1;		// C3: the greatest common checkpoint its clients told in this attempt (M48): older
						// checkpoints go (C4)
		int32_t taking = NO_STATE;	// C1: the step whose checkpoint the snapshot being taken is for
	} checkpoints;
	bool over = false;	// P3: its client has every token: it keeps the tokens alone, and does nothing more for it
};

// the relay feature, the same for nodes and clients (relay.cpp): its choices, and its messages
std::vector<int> pick_relays(std::vector<int> near, int most, uint64_t &rng);
bool relay_due(const Layout &lay, uint64_t now, uint64_t heard, uint64_t direct, uint64_t unheard, uint64_t since,
	       bool there, uint64_t &relayed);
Msg relay_wrap(Msg &&w, int to, const Msg &m);
bool relay_unwrap(const Msg &w, Msg &inner);

struct NodeProtocol {
	const Layout &lay;
	const Settings &set;
	const int id;
	Net &net;
	Compute &cmp;
	Store &store;
	uint64_t now = 0;
	std::optional<uint64_t> started;	// when it started (none: not yet)
	uint32_t incarnation = 1;	// a restart: + 1
	// this node's record
	int shard = -1;
	bool ready = false;
	uint64_t record_version = 0;	// incarnation << 32 | changes of shard or readiness
	uint32_t counter = 0;		// of the records it told
	std::vector<uint64_t> told_older;	// P5: by node, when this node last told it its record here was newer
	std::vector<uint64_t> taken_from;	// P5: by node, when a record of it was last taken here
	std::set<int> stores;
	uint32_t load_epoch = 0;	// the compute side's: a shard load starts a new one
	std::optional<uint64_t> load_again;	// R1: when its home shard, which could not be loaded, is loaded again
	// The others' records: whom to ask and whom to tell, and whom a dead end waits for (dead_end: a node it
	// does not have on a stage that can have the value is not waited for)
	Directory directory;
	// the clients heard from, as the directory has it of the nodes: when last heard, at all and directly,
	// when this node first sent one a message directly since it last said it heard this node (P8), and when
	// a question to one last went through others (relay.cpp); one not heard of for Settings::expire_s goes
	struct ClientLink {
		uint64_t heard = 0, direct = 0, unheard = 0, relayed = 0;
	};
	std::map<int, ClientLink> client_links;
	Pieces pieces;			// multicast messages in pieces being put together
	std::map<uint32_t, RequestState> requests;
	// the checkpoints this node's storage holds (M45; C1, C2, C4): by request, (shard, step) -> when put
	std::map<uint32_t, std::map<std::pair<int32_t, int32_t>, uint64_t>> checkpoints;
	// D3, on its way: given when asked: (request, shard, step, to whom) -> until when it is on its way (M47, R)
	std::map<std::tuple<uint32_t, int32_t, int32_t, int>, uint64_t> checkpoints_given;
	// ... being read from the storage (X13), (request, shard, step): the nodes that pulled it meanwhile, each
	// with the node its pull came through (-1: directly), sent it once it is read the way each pull came;
	// whether this node would start from it (C6)
	struct Reading {
		std::set<std::pair<int, int>> to;
		bool start = false;
	};
	std::map<std::tuple<uint32_t, int32_t, int32_t>, Reading> reading;
	uint64_t last_said = 0, rng = 0;
	uint32_t digest_turn = 0;	// the digests it answered: where the next answer's groups begin
	int via = -1;			// the node that passed on the message being handled (-1: none)
	// What this node measures of itself, for the simulation and the runtime's counts: nothing is decided
	// by them. What it sent of values, and how it pulled them (for measuring the settings: the waits, the
	// pushers, rule L; a multicast counts once; bytes are the messages' data); the assignments it took;
	// the most it kept (the nodes' memory decides steps_kept and chunk_len).
	struct Counts {
		uint64_t pushed = 0, pushed_bytes = 0;	// values and tokens pushed
		uint64_t pushed_rule_l = 0, pushed_rule_l_bytes = 0;	// ... of them by a node that pushes only
							// because what it made was pulled late (M47, L)
		uint64_t pushed_away = 0, pushed_away_bytes = 0;	// ... partial sums sent to a node of the stage
								// under another access switch (push.cpp)
		uint64_t rule_l_times = 0;		// the times rule L began: a late pull, on a node
							// that does not push by its records
		uint64_t answered = 0, answered_bytes = 0;	// values, tokens, requests given when asked
		uint64_t checkpoints_pushed = 0, checkpoints_pushed_bytes = 0;	// checkpoints sent to the nodes that store
		uint64_t checkpoints_answered = 0, checkpoints_answered_bytes = 0;	// ... and given when asked (M45)
		uint64_t pulls = 0, pulls_at_once = 0;	// pulls of values by name (one a node sent); of
							// the times it pulled, those at once (M50, M51)
		uint64_t pulled_partials = 0, pulled_inputs = 0, pulled_tokens = 0;	// names pulled: an all-reduce's
							// partial sum or sum, what a stage hands on, a token
		uint64_t said_no = 0;			// answers that what was pulled is not here
		uint64_t refused = 0, moves = 0;	// assignments not taken, taken
		uint64_t held_most = 0, held_most_request = 0;	// bytes of values kept: all requests, one
		uint64_t held_now = 0;			// ... at the last measure
		int pre_most = 0;			// requests whose prompt's values it had at once: computing a
							// step of a chunk, or keeping a value of one (M46)
		uint64_t told_older = 0;		// P5: nodes told that their record here is newer than theirs
		uint64_t incarnations_learnt = 0;	// ... and the times this node learnt so of its own
	} counts;

	NodeProtocol(const Layout &l, int id_, Net &n, Compute &c, Store &s)
		: lay(l), set(l.set), id(id_), net(n), cmp(c), store(s), directory(l, id_)
	{
		note_switches();
	}
	NodeProtocol(const Layout &l, int id_, Io &io) : NodeProtocol(l, id_, io, io, io) {}

	// events (from the compute side: with the load epoch it was in)
	// its memory empty: incarnation counts its restarts from 1, stored: the shards its storage holds
	void start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<CheckpointHeld> &checkpointed = {});
	void message(uint64_t t, Msg &&m);	// m.h.src: the sender (>= lay.N: a client)
	void tick(uint64_t t);			// at least every tick_ns()
	void partial_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce,
		      std::vector<char> &&partial);
	void sum_made(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce,
		      std::vector<char> &&sum);
	void done(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, Done &&d);
	void snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t n_past,
			    std::vector<char> &&blob);
	void loaded(uint64_t t, uint32_t load_epoch, bool ok);
	void stored(uint64_t t, int shard_);
	void checkpoint_read_done(uint64_t t, uint32_t req_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data);
	void lost(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version);	// the compute side lost the state
	uint64_t tick_ns() const { return lay.ns(set.tick_ms); }

	// the definitions (all of them functions of records)
	bool usable(const RequestState &c) const { return ready && c.state.held && !c.wait.stuck; }
	// C6: a node that pulls the checkpoint to start from says its state is usable until it has it or finds it
	// at a dead end (else the client would recompute again at once); so does one that has its own checkpoint
	// to start from, while its storage reads it (X13), as it will once started from it
	bool said_usable(const RequestState &c) const
	{
		return usable(c) || (fetching(c) && !c.wait.stuck) || own_checkpoint(c) != NO_STATE;
	}
	bool there(int n) const { return directory.there(n, now); }
	int keep_of(const RequestState &c, int32_t step, int T = 1) const;	// steps a value of that step is kept
	// the steps in flight at step i: stage 0 starts it once the last stage has done step i - this many
	int in_flight_at(const RequestState &c, int32_t i) const { return i < c.known.M ? set.chunks_in_flight : set.steps_in_flight; }

	// node.cpp
	RequestState &request_state(uint32_t id_, uint64_t attempt);
	void new_attempt(RequestState &c, uint64_t attempt);
	void over(RequestState &c);
	void drop_state(RequestState &c);
	Msg msg(Kind k, uint32_t req_id_ = 0, uint64_t attempt = 0) const;
	void to(int n, Msg &&m, bool reliable);
	bool hears(int n) const;
	void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

	// record.cpp
	Record record(bool with_stores, uint32_t req_id = 0) const;
	void tell(uint16_t why, const std::vector<int> &whom, uint32_t echo = 0, uint32_t req_id = 0);
	void record_msg(const Msg &m);
	void learn(int x, int32_t shard_, bool ready_, uint64_t version);
	uint64_t version_of(int x) const { return x == id ? record_version : directory[x].version; }	// of node x's record, as here
	int groups() const { return (lay.N + DIGEST_GROUP - 1) / DIGEST_GROUP; }
	uint64_t digest(int g) const;			// of the versions this node has of group g's nodes
	std::vector<char> versions(const std::vector<int> &gs) const;	// of groups gs' nodes (REC_VERSIONS)
	void versions_due();
	void digest_msg(const Msg &m);
	void versions_msg(const Msg &m);
	void records_of_msg(const Msg &m);
	void older_record(int src);
	void learnt_self(uint64_t seen);
	void assign_msg(const Msg &m);
	void move_to(int q, int from);

	// values.cpp
	Msg value_msg(const RequestState &c, const Name &n, const Value &v) const;
	Msg token_msg(const RequestState &c, int32_t step, const Token &t) const;
	Msg request_msg(const RequestState &c) const;
	void value_in(RequestState &c, const Msg &m);
	void request_in(RequestState &c, const Msg &m);
	void shape_in(RequestState &c, int32_t M, int32_t last);
	void set_token(RequestState &c, int32_t step, int32_t token, uint64_t made, bool mine);
	void pull_msg(RequestState &c, const Msg &m);
	std::vector<Name> wanted(const RequestState &c) const;
	std::vector<int> targets(const RequestState &c, const Name &n, bool wide) const;
	void unblock(RequestState &c);
	bool makes(int32_t shard_, const Name &n) const;
	bool beyond(const RequestState &c, const Name &n) const;
	// its next step's values are older than what the nodes that made them keep, by what this node knows
	bool behind(const RequestState &c) const { return c.state.held && c.state.done + 1 <= top(c) - keep_of(c, c.state.done + 1); }
	// Another hint: it has waited a poll period for what its next step needs, and the record of a
	// node of its own shard says that one is farther on in this attempt.
	bool lags(const RequestState &c) const;
	bool dead_end(const RequestState &c, const Name &n) const;
	bool made(const RequestState &c, const Name &n) const;
	void wait_for(RequestState &c);
	void pull(RequestState &c);
	void trim(RequestState &c);
	void measure();

	// steps.cpp
	void advance(RequestState &c);
	void try_sum(RequestState &c);
	void summed(RequestState &c, uint32_t allreduce, Value &sum);
	int32_t top(const RequestState &c) const;
	void tick_request(RequestState &c);
	void state_req_msg(RequestState &c, const Msg &m);
	void state_msg(RequestState &c, const Msg &m);
	// a whole state: its own or another node's checkpoint, or a node of its shard's (state transfer)
	Snapshot state_of(const RequestState &c, int32_t upto, std::vector<char> &&blob) const;
	void take_state(RequestState &c, int32_t step, Snapshot &&s);
	// where a request is and what it waits for, for a node that tells of a stall
	std::string describe_wait(const RequestState &c) const;

	// relay.cpp
	std::vector<int> relays(int n, int most);
	bool relay_due_to(int n);
	void ask_to(int n, Msg &&m);
	void answer(int n, Msg &&m, bool reliable);
	void answer_via(int n, int through, Msg &&m, bool reliable);
	void relay_msg(Msg &&m);

	// admit.cpp (M46)
	bool finished(const RequestState &c) const;
	bool passed(const RequestState &c) const;
	bool holds(const RequestState &c) const;
	bool waits(const RequestState &c) const;
	bool admitted(const RequestState &c) const;
	void give_back();

	// checkpoints.cpp (M45): the node's side of the three definitions and six rules (docs/protocol.md)
	// D1 the checkpoint: the steps it is taken at
	bool checkpoint_step(const RequestState &c, int32_t i) const;
	// D2 the givers: whom a checkpoint of shard q is pulled from; whether this node keeps one
	std::vector<int> checkpoint_givers(int32_t q) const;
	bool keeps_checkpoints_of(int32_t q) const;
	// D3 on its way: a pull of a checkpoint this node has, answered later; its read off the loop
	bool give_checkpoint(const RequestState &c, const Name &n, int src);
	Reading &read_checkpoint(uint32_t req_id_, int32_t q, int32_t step);
	// C1 take and keep
	void held_checkpoints(const std::vector<CheckpointHeld> &held);
	void take_checkpoint(RequestState &c, int32_t step);
	void checkpoint_ready(RequestState &c, std::vector<char> &&blob);
	void keep_checkpoint(uint32_t req_id_, int32_t q, int32_t step, std::vector<char> data);
	void checkpoint_msg(RequestState &c, Msg &m);
	// C2 tell
	std::vector<CheckpointSaid> checkpoints_said(uint32_t req_id_) const;
	// C3 the common checkpoint, as a poll tells it
	void common_heard(RequestState &c, uint64_t attempt, int32_t common);
	// C4 drop
	void drop_checkpoints(uint32_t req_id_, int32_t below);
	void expire_checkpoints();
	void forget_checkpoint(uint32_t req_id_, int32_t q, int32_t step);
	void drop_shard_checkpoints(int32_t q);
	// C6 get: the checkpoint to pull, the attempt's start or the common checkpoint its clients told, the later
	// (C5: the attempt carries its start); whether it is pulled; its own to start from; a dead end
	int32_t fetch_step(const RequestState &c) const { return std::max(attempt_start(c.attempt), c.checkpoints.common); }
	bool fetching(const RequestState &c) const { return ready && !c.state.held && fetch_step(c) >= 0; }
	bool pulls_checkpoint(const RequestState &c) const;
	int32_t own_checkpoint(const RequestState &c) const;
	void from_checkpoint(RequestState &c);
	void restore_checkpoint(RequestState &c, int32_t step, const std::vector<char> &data, int from);
	bool checkpoint_dead_end(const RequestState &c, const Name &n) const;

	// push.cpp
	bool pusher(const RequestState &c) const;
	bool pushes_by_record(const RequestState &c) const;
	void push(RequestState &c, const Name &n, Value &v);
	void count_push(bool by_rule_l, size_t bytes);
	// the access switches (they do not route multicast): whether the layout has more than one, and by
	// (switch, stage) how many nodes under it have their home shard on the stage
	bool switches = false;
	std::map<std::pair<int, int>, int> homes_under;
	void note_switches();
	int switch_of(int x) const;
	bool near_and_away(int x, int q, std::vector<int> &away) const;
	uint64_t partial_fan(int q) const;
	// M47: this node's link up as it reckons it, and how long values take to come
	uint64_t up_free = 0;
	void on_link(size_t bytes);
	uint64_t link_ns(uint64_t bytes) const;
	uint64_t value_bytes(const RequestState &c, const Name &n) const;
	uint64_t on_the_way(const RequestState &c) const;
	bool in_flight(const Value &v, int x) const;
	void gone_to(Value &v, int x);
	void push_token(RequestState &c, int32_t step);
};
