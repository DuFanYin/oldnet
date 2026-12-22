// A node (spec/integrated/, spec/lanes/; docs/protocol.md, "A node: one loop"): one loop that reconciles. What comes in
// goes to one place: what it is told is joined, what a node says of itself replaces what it said before (by its
// echo), a value is put where it is missing. Then, from its state, the node does what it can now (settle: the spec's
// actions, in order) and asks for what it lacks. It keeps no sessions: no one is waited for by name, nothing is
// acknowledged; a question leaves no trace on the node asked but what it is asked to make, what it waits to have, and
// what waits for its link up. A value still missing is asked again, of the same node while it heard the ask and has or
// makes the value, else of another.
//
// Its state is nested by how long it lives: the process (its shard, what it loaded, what its storage holds, what it heard
// of the others, the coordinator's role); its lanes, each told of one request at a time; a request's run in a lane (the
// request itself, its tokens, what it asks and gives of it), from its admission until it is over; the attempt (the KV
// cache, the step being computed, the request's values). When an outer one changes, the inner is made anew, not emptied
// piece by piece. The compute side's answers carry the load epoch, the run and the KV cache's version they were asked in:
// one of an earlier is not taken, so a new attempt or a new start may cut a step short at any time.
//
// Requests at once share the process and nothing else. What moves the node (another shard, the coordinator's role) is of
// the process and waits until every lane lets it (spare, leave_ok); the rest is each lane's own, as if it were alone.
//
// It holds the coordinator's role itself (TakeOver, StepDown), for every request and between them: then it serves no
// shard, asks every node in turn, admits requests into the lanes and decides (rules.h); everything the coordinator keeps
// is in what every node is told, so the next one in the order takes over with no handover.
#pragma once
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "protocol/datagram.h"
#include "protocol/evidence.h"
#include "protocol/graph.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/request_steps.h"
#include "protocol/rules.h"
#include "protocol/settings.h"
#include "protocol/uplink.h"
#include "protocol/values.h"

namespace protocol {

class Node {
public:
	Node(const Layout &l, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st);
	Node(const Node &) = delete;
	Node &operator=(const Node &) = delete;
	const Layout &layout;
	const Terms terms;	// the group's
	const Switches switches;
	const Timing times;
	const int id;

	// ---- events. Each comes with the device's time t.
	// the process starts, in its life (Life: its storage's incarnation, one more than the last, and a draw of its own);
	// its storage holds these shards and checkpoints
	void start(uint64_t t, Life life, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed = {});
	void message(uint64_t t, int from, std::vector<char> &&bytes);
	void tick(uint64_t t);		// at least every tick_ns()
	uint64_t tick_ns() const { return times.tick; }
	// the compute side's answers (ComputeSide), of a run (RunId::no)
	void partial_out(uint64_t t, uint32_t load_epoch, uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
			 std::vector<char> &&partial, size_t own = 0);
	void sum_out(uint64_t t, uint32_t load_epoch, uint32_t run_no, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
		     std::vector<char> &&sum);
	void done(uint64_t t, uint32_t load_epoch, uint32_t run_no, uint32_t kv_cache_version, int32_t step, StepResult &&result);
	void hidden_out(uint64_t t, uint32_t load_epoch, uint32_t run_no, uint32_t kv_cache_version, int32_t step, std::vector<char> &&hidden);
	void head_made(uint64_t t, uint32_t load_epoch, uint32_t run_no, int32_t step, std::vector<char> &&argmax);
	void kv_cache_lost(uint64_t t, uint32_t load_epoch, uint32_t run_no, uint32_t kv_cache_version);
	void snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t run_no, uint32_t kv_cache_version, int32_t n_past, std::vector<char> &&blob);
	void loaded(uint64_t t, uint32_t load_epoch, bool ok);
	// the storage's answers (NodeStorage)
	void checkpoint_read_done(uint64_t t, const CheckpointId &c, bool ok, std::vector<char> &&data);
	void checkpoint_written(uint64_t t, const CheckpointId &c);
	void shard_read_done(uint64_t t, int q, int r, bool ok, std::vector<char> &&data);
	void shard_written(uint64_t t, int q, int r);
	void rows_read_done(uint64_t t, uint32_t run_no, int g, int32_t step, bool ok, std::vector<char> &&data);

	// ---- what it is, as the simulation reads it: of itself; and of its lanes (0 .. lanes() - 1)
	const Self &self() const { return self_; }
	bool role() const { return role_.has_value(); }
	int32_t shard() const { return shard_; }
	bool shard_loaded() const { return loaded_ == shard_ && shard_ >= 0; }
	int lanes() const { return (int)lanes_.size(); }
	const Told &told(int k) const { return lanes_[(size_t)k].told; }
	const LaneRecord &record(int k) const { return lanes_[(size_t)k].rec; }
	uint32_t run_no(int k) const { return lanes_[(size_t)k].run ? lanes_[(size_t)k].run->id.no : 0; }	// 0: none
	std::map<int32_t, int32_t> tokens(int k) const	// by step
	{
		return lanes_[(size_t)k].run ? lanes_[(size_t)k].run->tokens : std::map<int32_t, int32_t>{};
	}
	// ... whether its memory has a value of the lane's request, whole; whether the coordinator would have it elsewhere
	bool has(int k, const Name &n) const { return held(lanes_[(size_t)k], n) != nullptr; }
	bool leaving() const { return wished() != shard_; }
	// What it did: the attempts it started as the coordinator, the requests it admitted, the shards it left for another,
	// the coordinator's role taken over; datagrams in and out, the bytes out; the pieces that came, and of them those of
	// what it held or no longer asked. Each named once, in NODE_COUNTS; each() gives every one with its name
#define NODE_COUNTS(X) X(recomputations) X(admissions) X(moves) X(take_overs) X(datagrams_in) X(datagrams_out) X(bytes_out) X(pieces_in) X(pieces_unused)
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
	const Evidence &evidence() const { return ev; }
	uint64_t held_bytes() const;	// of the values it holds whole and of what comes in pieces
	std::string waits() const;	// what it waits for, on a line: by lane, its KV cache and step, what it asks and of whom it asked

private:
	NodeNetwork &net;
	ComputeSide &cmp;
	NodeStorage &store;
	Graph graph;
	Evidence ev;
	Uplink up;		// its link up: what waits to leave, in what order, and what left
	Counts counts_;
	uint64_t now = 0;
	Self self_;		// what it says of itself, as of its last settle

	// ---- values on their way. One of a request is in the tables of the request's run, one of a shard's weights in the
	// process's: where a value goes follows from its name, and what is of no request here has nowhere to go
	struct Slot {			// a value coming in pieces
		uint32_t total = 0;
		std::vector<char> bytes;
		std::vector<bool> have;
		uint32_t missing = 0;
	};
	struct Asked {
		uint64_t at = 0;	// when last asked, or a piece last came (0: to be asked now)
		int32_t to = -1;	// the node it asks
		uint64_t since = 0;	// ... first asked: it heard the ask once it echoed a stamp of then or later
		uint32_t tries = 0;	// the nodes asked in turn
		uint32_t quiet = 0;	// asks since a piece last came: each waits twice as long as the one before
		uint32_t off = 0, len = 0;	// the window asked
	};
	struct Fetch {			// what it lacks: coming, and what it wants and asked for
		std::map<Name, Slot> coming;
		std::map<Name, Asked> asked;
		// a piece of a value it asked for: false, not one, or it came before; whole: the value, once every piece came
		bool take(const Piece &p, uint64_t now, std::optional<std::vector<char>> &whole);
		uint64_t held_bytes() const;
	};
	// checkpoint, a range of weights. Asked and not held, it is to be made (from: who asked, who holds what it is made
	// of); made, it is given to whoever asks, until no one has for a timeout
	// What it is to make or read for others, by name: the head's part of a stage before the last, the tables' rows, a
	// checkpoint, a range of weights. Asked and not held, it is to be made; made, it is a value it holds (Values, kept
	// while it is asked for) and this goes
	struct Job {
		bool making = false;	// it is being read of its storage
		uint64_t used = 0;	// when it was last asked for
		int32_t from = -1;	// who asked, who holds what it is made of
	};
	// an ask for what it lacks, answered once it holds it (made, taken or read), or dropped a timeout after it came: the
	// window asked and when
	struct Awaited {
		uint32_t off = 0, len = 0;
		uint64_t at = 0;
		uint64_t echo = 0;	// the asker's echo in the ask
	};
	struct Give {			// what others ask of it
		std::map<Name, Job> jobs;
		std::map<Name, std::map<int32_t, Awaited>> awaited;	// by asker
	};

	// ---- the process's (its life: Evidence::life)
	int32_t shard_ = -1;		// the shard it is on
	int32_t loaded_ = -1;		// the shard the compute side has loaded (-1: none)
	int32_t loading = -1;		// ... is loading
	uint32_t load_epoch = 0;
	std::set<int32_t> stored_shards;	// its storage's
	std::set<CheckpointId> checkpoints;	// its storage's, written
	std::set<CheckpointId> putting;		// ... put, not yet written
	struct Pulled {		// a shard's weights pulled into its storage, range by range
		int32_t q = -1;
		int32_t ranges = 0;
		std::set<int32_t> written, writing;
	};
	std::optional<Pulled> pulled;
	Fetch weights_in;		// ... their ranges, asked of others
	Give weights_out;		// ranges of the shards its storage holds, asked by others
	Values weights_read;		// ... those read of it, held while they are asked for
	uint32_t run_counter = 0, version_counter = 0;
	// the nodes heard holding the coordinator's role, until heard without it (believed until taken as absent): the shard
	// each would have it on (-1: none)
	std::map<int32_t, int32_t> coordinators;
	bool heard_by_others = false;	// a node it hears believes a coordinator (others_hear: a poll period's)
	uint64_t born = 0;
	bool listened = false;		// it has had a timeout since it began to hear a coordinator in, or a requester, having
					// heard of none, takes it as the coordinator
	// the coordinator's role, while it holds it
	struct Role {
		std::map<int32_t, int32_t> wishes;	// node -> shard
		uint32_t poll_at = 0;			// its turn through the nodes
		uint64_t poll_time = 0;			// ... the time its polls have reached
		std::set<int32_t> poll_now;		// told at once what it just decided: polled as it settles
		struct Unheard {
			uint64_t at = 0;		// when last polled
			uint32_t times = 0;		// ... again
		};
		// the nodes polled and not fresh: polled again, as a value is asked for again (ask_for), a while after, each time
		// twice as long, until heard or taken as absent: what it decides waits for them (Evidence::settled)
		std::map<int32_t, Unheard> unheard;
		int32_t turn = -1;			// the requester whose request it took in last: of several that wait, the next
		struct Intake {				// a request it takes in, to admit it
			RequestId request;
			Fetch fetch;
			Values values;			// the request itself, once it has come
		};
		std::optional<Intake> intake;
	};
	std::optional<Role> role_;

	// ---- the attempt's
	struct Step {
		int32_t i = 0;
		bool running = true;		// the compute side has it (until its next all-reduce or its end)
		int waiting = -1;		// the all-reduce it waits at (-1: none)
		int round = -1;			// the last all-reduce whose part it made (-1: none yet)
		int slicing = -1;		// the all-reduce whose slice it gave the compute side, the sum's slice to come back
		std::vector<char> head_own;	// at the head's all-reduce: its own best, before the gathered ones
	};
	struct Work {
		Attempt attempt;
		int32_t cache = NONE, since = NONE;
		uint32_t version = 0;
		std::optional<Step> step;
		bool snapshotting = false;
		int32_t reading = NONE;		// the step of a checkpoint read of its storage, to take
		int32_t heading = NONE;		// the step of the head's part being made for others
	};

	// ---- a request's run: from when it is told of its admission until it is told the request is done, or of the lane's next
	struct Run {
		RunId id;
		std::optional<Request> req;	// the request it holds, read
		RequestSteps steps;
		std::map<int32_t, int32_t> tokens;	// by step: the tokens it holds, read
		int32_t tokens_to = 0;		// the first step from the prompt's last whose token it lacks (0: no request yet),
						// moved on as the request and the tokens come
		Values values;			// the request's values it holds whole
		Fetch in;
		Give out;
		Work work;
	};

	// ---- the lanes
	struct Lane {
		int k = 0;			// its number
		RequestTerms terms;		// of the request in it: the group's, as it was admitted
		Told told;			// joined, and written by the coordinator's decisions
		std::optional<Run> run;		// while told is live: tell alone makes it and lets it go
		LaneRecord rec;			// what it says of it, as of its last settle: of told's admission
	};
	std::vector<Lane> lanes_;

	std::deque<Queued> outbox;
	// ---- node.cpp: the process
	void hear(Datagram &&d);
	void hear_requester(const Section &s);	// what a requester says of its request, whatever lane it is in
	void note_shard(int32_t x, int32_t q, bool role);
	void forget_requesters();
	void probe();
	uint32_t probe_turn = 0;
	Self make_self() const;
	// what every datagram to `to` carries: its lanes, `first` before the others (-1: in turn), as many as keep its header
	// within `most` bytes
	Datagram head_to(int32_t to, int first, size_t most);
	uint32_t lane_turn = 0;
	uint64_t send(int32_t to, Datagram &&d);	// its stamp's clock: the time, each datagram's later than the one before
	uint64_t stamped = 0;
	void settle();
	bool next();			// one action taken: the process's, then each lane's
	void tell(Lane &l, const Told &t);	// joined: a run ends, and one begins
	void drop_kv_caches();
	bool keeps_kv_cache() const;	// of any lane
	void retain();
	bool load();
	void put_weights(const Name &n, std::vector<char> &&bytes);
	bool ranks_before(int32_t x, const LaneRecord &r, const Lane &l) const;
	bool spare() const;
	bool leave_ok() const;
	bool take_over_ok() const;
	bool others_hear() const;	// a node it hears believes a coordinator: it walks the nodes heard, once a poll period
	int32_t coordinator() const;	// the first in the order of the coordinators heard (-1: none)
	int32_t wished() const;		// the shard that one would have it on (its own: none other)
	std::vector<int32_t> preds() const;
	std::vector<int32_t> mates() const;	// the other nodes on its shard, heard
	const LaneRecord *fresh_record(int32_t x, const Lane &l) const;	// node x's, of the lane's request (at_start: x is not told of it)
	Lane *lane_of_run(uint32_t run_no);	// (none: the run is over)
	Lane *lane_of_run(uint32_t load_epoch, uint32_t run_no);	// ... or its shard is loaded no more
	Lane *lane_of(const CheckpointId &c);	// ... the run the checkpoint is of
	int lane_of(const RequestId &r) const;	// a lane with a run of the request (-1: none)
	bool on_shard() const { return !role_ && shard_ >= 0; }
	int stage() const { return layout.stage(shard_); }
	uint64_t period_at = 0;

	// ---- node_run.cpp: a request's run in a lane
	LaneRecord make_record(const Lane &l) const;
	bool next_in(Lane &l);
	bool follow(Lane &l);
	void drop_kv_cache(Lane &l);
	const std::vector<char> *held(const Lane &l, const Name &n) const;
	AllreduceBytes round_bytes(const Lane &l, int sg, uint8_t j, int32_t i) const;	// stage sg's partial sums of all-reduce j of step i
	Recipe recipe(const Lane &l, int32_t i) const;	// of step i of the lane's request on its shard (Graph::recipe)
	const std::vector<char> *snapshot_held(const Lane &l, int32_t q, int32_t c) const;	// of any node's packing
	std::vector<const std::pair<const Name, Values::Held> *> snapshots_held(const Lane &l, int32_t q) const;
	void put(Lane &l, const Name &n, std::vector<char> &&bytes);
	std::vector<int32_t> step_tokens(const Lane &l, int32_t i) const;
	bool rows_tokens(const Lane &l, int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const;
	void retain(Lane &l);
	int32_t catch_up_target(const Lane &l) const;
	bool stores(const Lane &l, int32_t q, int32_t step) const;	// its storage, the request's checkpoint of shard q
	bool take_kv_cache(Lane &l);
	bool save(Lane &l);
	const std::pair<const Name, Values::Held> *packed_held(const Lane &l) const;	// the snapshot it packed of its KV cache (one at most)
	bool snapshot_needed(const Lane &l, const Name &n, const Values::Held &s) const;
	const std::pair<const Name, Values::Held> *packed_to_give(const Lane &l) const;	// ... the snapshot it packed of it, still to give
	bool has_input(const Lane &l, int32_t i, StepJob &job) const;
	bool compute_step(Lane &l);
	bool give_sums(Lane &l);

	// ---- node_fetch.cpp: what it lacks, and takes of others
	struct Want {
		Name name;		// a snapshot's of by -1: of any node's packing
		int32_t hint = -1;	// a node that holds it, likely
	};

	std::vector<Want> wants(const Lane &l) const;
	void want(const Lane &l, std::vector<Want> &out, const Name &n, int32_t hint = -1) const;
	void want_sum(const Lane &l, std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const;
	void want_round(const Lane &l, std::vector<Want> &out, const Round &a) const;
	std::vector<Want> weights_wanted() const;
	int32_t target(const Fetch &f, const Want &w, uint32_t tries, const Lane *l) const;
	uint32_t place() const;	// its place among its stage's nodes: whom of several alike it asks
	bool sticks(const Name &n, const Asked &a, const Lane *l) const;	// asked again of the node asked last
	// x holds n, or makes it, by what it said (e: its entry; l: the lane n's request is in, none for weights): a node by its
	// record (Graph), a requester its request and the tokens it collected
	bool holds(int32_t x, const Entry &e, const Name &n, const Lane *l) const;
	bool makes(int32_t x, const Entry &e, const Name &n, const Lane *l) const;
	void ask();
	void ask_for(Fetch &f, const std::vector<Want> &ws, const Lane *l, std::map<int32_t, Datagram> &out);
	void take(const Piece &p);

	// ---- node_give.cpp: what others ask of it
	void answer(const Datagram &d);
	void make_for(Lane &l, const Name &n, int32_t from);	// asked of it and not held: made or read for whoever asks next
	void give_awaited(Give &g, const Lane *l);
	void drain();			// what waits for its link up: as much as it takes by the next tick
	void serve_made(Lane &l);
	void serve_weights();
	void expire(Give &g, Values &v) const;
	void made_for(Give &g, Values &v, const Name &n, std::vector<char> &&bytes, uint64_t used);
	void not_made_for(Give &g, Values &v, const Name &n, const uint64_t *used);

	// ---- node_slices.cpp: all-reduces in slices (Settings::allreduce_slices)
	bool sliced(const Lane &l, int sg, uint8_t j, int32_t i) const;
	std::optional<std::vector<char>> slice_held(const Lane &l, const Name &n) const;	// a slice it holds, or cuts of what it holds
	void want_slices(const Lane &l, std::vector<Want> &out, const Round &a) const;
	bool give_slices(Lane &l, const Round &a);

	bool makes(int32_t x, const Entry &e, const Name &n, const Lane *l, bool soon = false) const;
	bool will_have(const Lane &l, const Name &n) const;
	void keep_ask(Give &g, const Lane *l, const Name &n, int32_t from, const Awaited &w);
	// ---- node_coordinator.cpp: the coordinator's role, while it holds it
	void poll(int32_t x);
	void coordinate();
	std::vector<Believed> believed(const Lane &l) const;
	std::vector<Guest> guests_for(int32_t x) const;
	void decide();			// its decisions, once a poll period: they walk every node's record
	void decide_on(Lane &l);
	void assign();
	const Told *waiting(int32_t x) const;	// requester x's request, if it waits for a lane
	bool admit();
};

}	// namespace protocol
