// The protocol: every rule of the distributed system, for one node (docs/protocol.md). Single-threaded and
// deterministic: it does no I/O, reads no clock and computes nothing of the model. Events come in as calls
// (each with the time), effects go out through Io. The simulation (simulator/) drives hundreds of them with
// a made-up network, made-up compute and virtual time; the runtime (runtime/) drives one per process with
// real ones.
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
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "protocol/directory.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/order.h"
#include "protocol/relay.h"
#include "protocol/request.h"

// An all-reduce of partial sums of `bytes` bytes on this layout, link and settings, the first `own` of each a node's
// own (partial_out): whether it goes in slices, and the bytes it puts on a node's busiest link, whole or in slices
// (steps.cpp)
bool allreduce_in_slices(const Layout &lay, const Link &link, const Settings &set, size_t bytes, size_t own = 0);
double allreduce_link_bytes(const Layout &lay, const Link &link, const Settings &set, size_t bytes, bool slices, size_t own = 0);

struct NodeProtocol {
	const Layout &lay;
	const Link &link;
	const Settings &set;
	const int id;
	Net &net;
	Compute &cmp;
	Store &store;
	uint64_t now = 0;
	// when it last ran (a message or a tick), and when it last found that it had not run for two poll periods (0:
	// never): what it handles then may have waited for it, of an age it cannot tell (ran)
	uint64_t last_ran = 0, stalled = 0;
	void ran(uint64_t t);
	// A decision that waits for a time (of what a request waits for: R4's pulls and asks, the nodes asked wide, a dead
	// end, a checkpoint's pieces taken lost) is taken at that time: each such time not yet come is noted (reached),
	// and the node is woken at the earliest (Net::wake_at), not only at its next tick
	mutable uint64_t due = 0;	// the earliest noted since it last ticked (0: none)
	uint64_t wake_due = 0;		// the time it asked to be woken for one (0: none)
	bool reached(uint64_t t) const;
	void wake_for_due();
	std::optional<uint64_t> started;	// when it started (none: not yet)
	uint32_t incarnation = 1;	// a restart: + 1
	// this node's record
	int shard = -1;
	bool ready = false;
	uint64_t record_version = 0;	// incarnation << 32 | changes of shard or readiness
	uint32_t counter = 0;		// of the records it told
	std::vector<uint64_t> told_older;	// by node, when this node last told it its record here was newer
	std::vector<uint64_t> taken_from;	// by node, when a record of it was last taken here
	std::set<int> stores;
	uint32_t load_epoch = 0;	// the compute side's: a shard load starts a new one
	std::optional<uint64_t> load_again;	// R1: when its home shard, which could not be loaded, is loaded again
	// The others' records: whom to ask and whom to tell, and whom a dead end waits for (dead_end: a node it
	// does not have on a stage that can have the value is not waited for)
	Directory directory;
	// what this node heard from the clients heard from, and sent them, as the directory has it of the nodes
	// (relay.h); one not heard of for Settings::expire_s goes
	std::map<int, Contact> client_contacts;
	std::map<uint32_t, RequestState> requests;
	// the checkpoints this node's storage holds (C1, C2, C4): by request, (shard, step) -> when put, and whether
	// the storage has written it (it outlives the process then)
	struct HeldCheckpoint {
		uint64_t t = 0;
		bool written = false;
	};
	std::map<uint32_t, std::map<std::pair<int32_t, int32_t>, HeldCheckpoint>> checkpoints;
	// ... being read from the storage, (request, shard, step): the nodes that pulled it meanwhile, each
	// with the node its pull came through (-1: directly) and the pieces it wants (WANT_ALL: all), sent
	// them once it is read the way each pull came; whether this node would start from it (C6)
	struct Reading {
		std::map<std::pair<int, int>, std::vector<Want>> to;
		std::set<int> push;	// a pusher's copy to these, once read (push_copy)
		bool start = false;
	};
	std::map<std::tuple<uint32_t, int32_t, int32_t>, Reading> reading;
	uint64_t last_said = 0, rng = 0;
	uint32_t digest_turn = 0;	// the digests it answered: where the next answer's groups begin
	int via = -1;			// the node that passed on the message being handled (-1: none)
	// D3: its two ends as it reckons them (link.h): what it sends, and what of it waits to go behind the rest; what
	// comes to it in pieces, asked a window at a time
	Uplink up{ link };
	Downlink down{ link, set };
	uint8_t state_copy = 0;		// D3: the last copy of a whole state it packed (Name::copy)
	// What this node measures of itself, for the simulation and the runtime's counts: nothing is decided
	// by them. What it sent of values, and how it pulled them (for measuring the settings: the waits, the
	// pushers, rule L; a multicast counts once; bytes are the messages' data); the assignments it took;
	// the most it kept (the nodes' memory decides steps_kept and chunk_len). Each is named once, in
	// NODE_COUNTS (its type, its name: X(type, name)); each() gives every one with its name.
#define NODE_COUNTS(X) \
	X(uint64_t, pushed) X(uint64_t, pushed_bytes)	/* values and tokens pushed */ \
	/* ... of them by a node that pushes only because what it made was pulled late (rule L) */ \
	X(uint64_t, pushed_rule_l) X(uint64_t, pushed_rule_l_bytes) \
	/* ... partial sums sent to a node of the stage under another access switch (push.cpp) */ \
	X(uint64_t, pushed_away) X(uint64_t, pushed_away_bytes) \
	/* the times rule L began for a node or client: a late pull, on a node that does not push by its records */ \
	X(uint64_t, rule_l_times) \
	/* ... pushes by rule L to every node that takes the value (most of them pulled late) */ \
	X(uint64_t, pushed_rule_l_all) \
	/* values, tokens, requests given when asked (a value in pieces: once, its bytes those of the pieces given) */ \
	X(uint64_t, answered) X(uint64_t, answered_bytes) \
	X(uint64_t, checkpoints_pushed) X(uint64_t, checkpoints_pushed_bytes)	/* checkpoints sent to the nodes that store */ \
	X(uint64_t, checkpoints_answered) X(uint64_t, checkpoints_answered_bytes)	/* ... and given when asked */ \
	X(uint64_t, states_given) X(uint64_t, states_given_bytes)	/* whole states given to a node of the shard */ \
	/* pulls of values by name (one a node sent); of the times it pulled, those at once (values.cpp) */ \
	X(uint64_t, pulls) X(uint64_t, pulls_at_once) \
	/* names pulled: an all-reduce's partial sum or sum, what a stage hands on, a token */ \
	X(uint64_t, pulled_partials) X(uint64_t, pulled_inputs) X(uint64_t, pulled_tokens) \
	X(uint64_t, asked)		/* ... of them asked about, none of it in (WANT_ASK, WANT_SAY) */ \
	X(uint64_t, asked_say)		/* ... of those, asked only to say (WANT_SAY) */ \
	X(uint64_t, pulled_pieces)	/* ... of them whose pieces were pulled from one node (WANT_ALL, WANT_THESE) */ \
	/* pieces of a value given when pulled by piece (WANT_THESE); of a checkpoint or whole state, asked again by \
	   the taker (lost) */ \
	X(uint64_t, repaired) X(uint64_t, repaired_bytes) \
	X(uint64_t, bulk_asks)		/* asks of a checkpoint's or whole state's pieces, a window each */ \
	X(uint64_t, partials_whole_bytes)	/* partial sums and sums given whole when pulled (not by piece) */ \
	X(uint64_t, allreduce_in_bytes)	/* bytes of partial sums and sums (or their slices) that came to it */ \
	X(uint64_t, allreduce_sums)	/* all-reduces that came to their sum here */ \
	X(uint64_t, said_no)		/* answers that what was pulled is not here, or not given now */ \
	X(uint64_t, pieces_whole)	/* values put together from pieces */ \
	X(uint64_t, pieces_again) X(uint64_t, pieces_wrong)	/* pieces that came again; that did not fit */ \
	/* pieces that came and were taken (new); that came for a value this node no longer takes (it has it whole, \
	   or its step went) */ \
	X(uint64_t, pieces_taken) X(uint64_t, pieces_not_taken) \
	X(uint64_t, caught_behind)	/* times this node began catching up (catching_up) */ \
	X(uint64_t, promises_kept)	/* nodes told of a value made that they asked about before (promise) */ \
	X(uint64_t, heads)		/* the head's rows computed for the last stage, on a node of another stage */ \
	/* values whose missing pieces were pulled as lost by what came after them from the nodes that send them \
	   (sender_passed), the link not quiet */ \
	X(uint64_t, lost_by_order) \
	X(uint64_t, refused) X(uint64_t, moves)	/* assignments not taken, taken */ \
	X(uint64_t, held_most) X(uint64_t, held_most_request)	/* bytes of values kept: all requests, one */ \
	X(uint64_t, held_now)		/* ... at the last measure */ \
	/* requests whose prompt's values it had at once: computing a step of a chunk, or keeping a value of one */ \
	X(int, pre_most) \
	X(uint64_t, told_older)		/* nodes told that their record here is newer than theirs */ \
	X(uint64_t, incarnations_learnt)	/* ... and the times this node learnt so of its own */ \
	/* on stage 0: the most steps a prompt's chunk it began was beyond the last stage's, as it knew of it (at \
	   most chunks_in_flight) */ \
	X(int, chunks_ahead_most)
	struct Counts {
#define X(t, n) t n = 0;
		NODE_COUNTS(X)
#undef X
		template <class F> void each(F &&f) const
		{
#define X(t, n) f(#n, n);
			NODE_COUNTS(X)
#undef X
		}
	} counts;

	NodeProtocol(const Layout &l, const Link &k, const Settings &s, int id_, Net &n, Compute &c, Store &st)
		: lay(l), link(k), set(s), id(id_), net(n), cmp(c), store(st), directory(l, s, id_)
	{
	}
	NodeProtocol(const Layout &l, const Link &k, const Settings &s, int id_, Io &io) : NodeProtocol(l, k, s, id_, io, io, io) {}

	// events (from the compute side: with the load epoch it was in)
	// its memory empty: incarnation counts its restarts from 1, stored: the shards its storage holds
	void start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<CheckpointHeld> &checkpointed = {});
	void message(uint64_t t, Msg &&m);	// m.h.src: the sender (>= lay.N: a client)
	void tick(uint64_t t);			// at least every tick_ns()
	// own: the partial sum's first bytes that are this node's own, which the all-reduce's value takes as they are, in
	// rank order (a node's share of a value put together; the head's best token, whose best is taken: all of it);
	// the rest is added word by word, and only that goes in slices
	void partial_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce,
		      std::vector<char> &&partial, size_t own = 0);
	void sum_made(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce,
		      std::vector<char> &&sum);
	void slice_made(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, uint32_t allreduce,
			uint32_t slice, std::vector<char> &&sum);
	void done(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step, Done &&d);
	// the head (HEAD_ALLREDUCE): the last stage's input to it, made in the step before its all-reduce; on a node of
	// another stage, the best token of its shard's rows of it (Compute::head)
	void hidden_out(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t step,
			std::vector<char> &&hidden);
	void head_made(uint64_t t, uint32_t load_epoch, uint32_t req_id, int32_t step, std::vector<char> &&best);
	void snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t n_past,
			    std::vector<char> &&blob);
	void loaded(uint64_t t, uint32_t load_epoch, bool ok);
	void stored(uint64_t t, int shard_);
	void checkpoint_read_done(uint64_t t, uint32_t req_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data);
	void checkpoint_written(uint64_t t, uint32_t req_id, int32_t q, int32_t step);	// the storage wrote it
	void lost(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version);	// the compute side lost the state
	void woken(uint64_t t);		// asked for (Net::wake_at): its link up free, as it reckons, or a decision's time come
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }

	// the definitions (all of them functions of records)
	bool usable(const RequestState &c) const { return ready && c.state.held && !c.wait.stuck; }
	// C6: a node that pulls a checkpoint to start from says its state is usable until it has it or finds every
	// one it could take at a dead end (else the client would recompute again at once), unless its state cannot
	// go on (the client counts what it was told of: R10); so does one that has its own checkpoint to start from,
	// while its storage reads it, as it will once started from it
	bool said_usable(const RequestState &c) const
	{
		return usable(c) || (fetching(c) && !c.wait.stuck) || best_source(c).own;
	}
	bool there(int n) const { return directory.there(n, now); }
	int keep_of(const RequestState &c, int32_t step, int T = 1) const;	// steps a value of that step is kept
	// the steps in flight at step i: stage 0 starts it once the last stage has done step i - this many
	int in_flight_at(const RequestState &c, int32_t i) const { return i < c.known.M ? set.chunks_in_flight : set.steps_in_flight; }

	// node.cpp
	RequestState &request_state(uint32_t id_, uint64_t attempt);
	void new_attempt(RequestState &c, uint64_t attempt);
	void over(RequestState &c);
	void drop_state(RequestState &c, bool all = false);
	Msg msg(Kind k, uint32_t req_id_ = 0, uint64_t attempt = 0) const;
	void to(int n, Msg &&m, bool reliable);
	bool hears(int n) const;
	void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

	// record.cpp
	Record record(bool with_stores, uint32_t req_id = 0, const std::vector<int> &about = {}) const;
	void tell(uint16_t why, const std::vector<int> &whom, uint32_t echo = 0, uint32_t req_id = 0,
		  const std::vector<int> &about = {});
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
	void ready_answer(int x, int32_t q);
	void older_record(int src);
	void learnt_self(uint64_t seen);
	void assign_msg(const Msg &m);
	void move_to(int q, int from);

	// values.cpp
	Msg value_msg(const RequestState &c, const Name &n, const Value &v) const;
	Msg token_msg(const RequestState &c, int32_t step, const Token &t) const;
	Msg request_msg(const RequestState &c) const;
	void value_in(RequestState &c, Msg &&m);
	bool piece_in(RequestState &c, const Name &n, Msg &m);
	bool takes(const RequestState &c, const Name &n, const Msg &m) const;
	void request_in(RequestState &c, const Msg &m);
	void shape_in(RequestState &c, int32_t M, int32_t last);
	void set_token(RequestState &c, int32_t step, int32_t token, uint64_t made, bool mine);
	void pull_msg(RequestState &c, const Msg &m);
	std::vector<Name> wanted(const RequestState &c) const;
	std::vector<int> targets(const RequestState &c, const Name &n, bool wide) const;
	void unblock(RequestState &c);
	bool makes(int32_t shard_, const Name &n) const;
	// The head (HEAD_ALLREDUCE): a partial sum of its all-reduce, of any shard; the last stage's input to it, as a node
	// of another stage takes it. The stage whose all-reduce a partial sum is of (the head's: the last stage's, whose
	// partners take the others' stages'), and the shards whose partial sums all-reduce j of stage g adds, in the order
	// they are added (the head's: the last stage's)
	bool head_partial(const Name &n) const { return n.kind == V_PARTIAL && n.allreduce == HEAD_ALLREDUCE; }
	// the token of step i this node has (NO_TOKEN: none)
	int32_t token_of(const RequestState &c, int32_t i) const
	{
		auto it = c.kept.ys.find(i);
		return it == c.kept.ys.end() ? NO_TOKEN : it->second.token;
	}
	bool head_input(const Name &n) const { return n.kind == V_HIDDEN && n.at == lay.G - 1 && shard >= 0 && !lay.last_stage(shard); }
	// on a node of a stage before the last, the head's values of no state: the last stage's input to the head, this
	// node's partial sum of the head (and the promises of it)
	bool head_value(const Name &n) const
	{
		return head_input(n) || (head_partial(n) && n.at == shard && shard >= 0 && !lay.last_stage(shard));
	}
	int32_t sum_stage(const Name &n) const { return n.allreduce == HEAD_ALLREDUCE ? lay.G - 1 : lay.stage(n.at); }
	std::vector<int32_t> ar_shards(int g, uint32_t allreduce) const;
	bool takes_head_input(const RequestState &c, int32_t step) const;
	void head_next(RequestState &c);
	Value handed_on(const RequestState &c, const std::vector<char> &hidden) const;
	Value made_here(const RequestState &c, std::vector<char> &&d) const;
	size_t head_partial_bytes(int32_t q) const;
	bool beyond(const RequestState &c, const Name &n) const;
	// its next step's values are older than what the nodes that made them keep, by what this node knows
	bool behind(const RequestState &c) const { return c.state.held && c.state.done + 1 <= top(c) - keep_of(c, c.state.done + 1); }
	// Another hint: it has waited a poll period for what its next step needs, and the record of a
	// node of its own shard says that one is farther on in this attempt.
	bool lags(const RequestState &c) const;
	bool dead_end(const RequestState &c, const Name &n) const;
	bool made(const RequestState &c, const Name &n) const;
	int64_t making_order(const Name &n) const;
	void made_by_in(RequestState &c, int x, const Name &n, const Msg &m);
	bool passed(const RequestState &c, const Name &n, int x) const;
	int sender_passed(const RequestState &c, const Name &t) const;
	int32_t sent_from(const Name &n) const;
	bool all_made(const RequestState &c) const;
	void wait_for(RequestState &c);
	uint64_t wait_of(const Name &n) const;
	Name in_group(const Name &n) const;
	bool still_coming(const RequestState &c) const;
	uint64_t answer_time(const RequestState &c, int x) const;
	bool overdue(const RequestState &c, int x) const;
	bool silent(const RequestState &c, int x) const;
	bool pusher_of(const RequestState &c, int x, const Name &n) const;
	bool ask_due(const RequestState &c, int x) const;
	bool asked_for(const RequestState &c, const Name &grp) const;
	void pull(RequestState &c);
	void pull_pieces(RequestState &c);
	bool has_by_evidence(const RequestState &c, const Name &n, int x) const;
	Name pulled_as(const RequestState &c, const Name &n) const;
	std::vector<int> ask_order(std::vector<int> v, uint64_t thing, const std::function<int(int)> &has, const std::function<bool(int)> &busy) const;
	void trim(RequestState &c);
	void trim_heads(RequestState &c);
	void measure();

	// steps.cpp
	RequestState *of_state(uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version);
	RequestState *computing_step(uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t step);
	void advance(RequestState &c);
	void try_sum(RequestState &c);
	void try_slices(RequestState &c);
	void summed(RequestState &c, uint32_t allreduce, Value &sum);
	void summed_slices(RequestState &c, uint32_t allreduce);
	void gone_partials(RequestState &c, uint32_t allreduce);
	int32_t top(const RequestState &c) const;
	bool has_input(const RequestState &c, int32_t i) const;
	void tick_request(RequestState &c);
	std::vector<int> state_asked(RequestState &c);
	bool state_coming(const RequestState &c) const;
	bool takes_state(const RequestState &c, int32_t step) const;
	void state_req_msg(RequestState &c, const Msg &m);
	void state_msg(RequestState &c, Msg &m);
	void say_state_coming(const RequestState &c, int x, int through, const Name &n);
	bool give_state(const RequestState &c, const Want &w, int src, bool *waiting = nullptr);
	// a whole state: its own or another node's checkpoint, or a node of its shard's (state transfer: with the
	// values it made that it keeps, transfer_values)
	Snapshot state_of(const RequestState &c, int32_t upto, std::vector<char> &&blob, bool values = false) const;
	void take_state(RequestState &c, int32_t step, Snapshot &&s);
	// where a request is and what it waits for, for a node that tells of a stall
	std::string describe_wait(const RequestState &c) const;

	// relay.cpp
	std::vector<int> relays(int n, int most);
	int relay_for(int n);	// node.cpp
	bool relay_due_to(int n);
	void ask_to(int n, Msg &&m);
	void answer(int n, Msg &&m, bool reliable);
	void answer_via(int n, int through, Msg &&m, bool reliable);
	void relay_msg(Msg &&m);

	// admit.cpp: how many requests a node of stage 0 has in their prompt at once (n_pre)
	bool finished(const RequestState &c) const;
	bool passed(const RequestState &c) const;
	bool holds(const RequestState &c) const;
	bool waits(const RequestState &c) const;
	bool admitted(const RequestState &c) const;
	void give_back();

	// checkpoints.cpp: the node's side of the three definitions and six rules (docs/protocol.md)
	// D1 the checkpoint: the steps it is taken at
	bool checkpoint_step(const RequestState &c, int32_t i) const;
	// D2 the holders: whom a checkpoint is pulled from; whether this node keeps one
	std::vector<int> checkpoint_holders(const RequestState &c, const Name &n) const;
	std::vector<int> checkpoint_asked(RequestState &c, const Name &n);
	bool keeps_checkpoints_of(int32_t q) const;
	// D3 on its way: a pull of a checkpoint this node has, answered later; its read off the loop; its pieces, sent
	// when nothing else waits for this node's link up; whether one is on its way to a node, and for how long
	bool give_checkpoint(const RequestState &c, const Want &w, int src, bool *waiting = nullptr);
	void answer_checkpoint(const RequestState &c, int32_t q, int32_t step, int src, int through, const std::vector<char> &data,
			       const Want &w, bool *waiting = nullptr);
	Reading &read_checkpoint(uint32_t req_id_, int32_t q, int32_t step);
	size_t send_given(const Giving &g, int through, const MsgHeader &h, const std::vector<char> &data, const Want *w,
			  bool *waiting = nullptr);
	void pace();
	bool given_coming(const Giving &g) const;
	uint64_t given_until(const Giving &g) const;
	// C1 take and keep
	void held_checkpoints(const std::vector<CheckpointHeld> &held);
	void take_checkpoint(RequestState &c, int32_t step);
	void checkpoint_ready(RequestState &c, std::vector<char> &&blob);
	void push_next(RequestState &c);
	void push_choose(RequestState &c, int32_t line);
	void push_copy(const RequestState &c, const Name &n, int x, const std::vector<char> &data);
	void keep_checkpoint(uint32_t req_id_, int32_t q, int32_t step, std::vector<char> data);
	void checkpoint_msg(RequestState &c, Msg &m);
	bool keeps_checkpoint(const RequestState &c, int32_t q, int32_t step) const;
	// C2 tell
	std::vector<CheckpointSaid> checkpoints_said(uint32_t req_id_) const;
	// C3 the common checkpoint, as a poll tells it
	void common_heard(RequestState &c, uint64_t attempt, int32_t common, int32_t below);
	int32_t drop_line(const RequestState &c) const { return set.two_levels ? c.checkpoints.below : c.checkpoints.common; }
	// C4 drop
	void drop_checkpoints(uint32_t req_id_, int32_t below);
	void expire_checkpoints();
	void forget_checkpoint(uint32_t req_id_, int32_t q, int32_t step);
	void drop_shard_checkpoints(int32_t q);
	// C6 get: where this node takes the request's state from now: its own checkpoint (the empty state among them),
	// or one it pulls (NO_STATE: none); whether it pulls one; a step found at a dead end
	struct Source {
		int32_t step = NO_STATE;
		bool own = false;
	};
	Source best_source(const RequestState &c) const;
	bool fetching(const RequestState &c) const;
	bool dead_checkpoint(const RequestState &c, int32_t step) const;
	void from_checkpoint(RequestState &c);
	void take_empty(RequestState &c);
	void restore_checkpoint(RequestState &c, int32_t step, const std::vector<char> &data, int from);
	bool checkpoint_dead_end(const RequestState &c, const Name &n) const;
	void checkpoint_pieces(RequestState &c, const Name &n);
	// D3 at the taker: a checkpoint or a whole state coming in pieces, taken as its state (0), as a copy it keeps
	// (1), or not (-1); the rest asked a window at a time (Downlink)
	int bulk_class(const RequestState &c, const Name &n) const;
	void bulk_asks();
	void bulk_tick();

	// push.cpp
	bool pushes_by_record(const RequestState &c) const { return pushes_by_record(c, id, false); }
	bool pushes_by_record(const RequestState &c, int x, bool output, int most = -1, int domain = -1) const;
	static bool output_of(const Name &n);	// what pushes_by_record's output is for n
	bool pushes_to(const RequestState &c, int x, const Name &n, int y) const;
	std::vector<int> pushed_by(const RequestState &c, int x, const Name &n, const std::vector<int> &takers) const;
	bool pushes_here(const RequestState &c, int x, bool output) const;
	int pushers_of(const Name &n) const;
	bool catching_up(const RequestState &c, int x) const;
	void lag_begins(RequestState &c);
	std::vector<int> push_to(const RequestState &c, const std::vector<int> &takers, bool &all) const;
	void push(RequestState &c, const Name &n, Value &v);
	void push_slices(RequestState &c, uint32_t allreduce, int32_t step);
	void promise(RequestState &c, const Name &n, int src, bool ask);
	void keep_promises(RequestState &c, const Name &n, const std::function<Msg()> &msg_of, bool fits, const std::function<bool(int)> &pushed);
	void made_value(RequestState &c, const Name &n, Value &v);
	void count_push(bool by_rule_l, size_t bytes);
	void late(RequestState &c, int src, uint64_t born, size_t bytes, int32_t waited_ms, bool sent_there);
	size_t send_pieces(int x, const Msg &m, const Want *w, size_t *pieces = nullptr);
	size_t send_these(int x, std::vector<Msg> &&ps);
	size_t relay_pieces(int r, int x, const std::vector<Msg> &ps);
	void on_its_way(Coming &k, const Name &n, const Msg &m) const;
	bool with_parity(const RequestState &c, const Name &n, int x, int y) const;
	bool parity_to(const RequestState &c, const Name &n, int y) const;
	std::vector<Msg> pushed_pieces(const RequestState &c, const Name &n, const Msg &m, int y) const;
	struct InTurn {		// a value sent in turn with others (send_in_turn) to a node, its parity after all
		int to;
		const Msg *m;
		bool parity;
	};
	void send_in_turn(const std::vector<InTurn> &to);
	void push_to_stage(RequestState &c, const Name &n, Value &v, int s);
	void push_to_shard(RequestState &c, const Name &n, Value &v, int q);
	bool near_and_away(int x, int q, int g, std::vector<int> &away) const;
	int mc_of(int x) const;
	bool in_flight(const Value &v, int x) const;
	bool sent_there(const Value &v, int x) const;
	void gone_to(Value &v, int x);
	void push_token(RequestState &c, int32_t step);
};
