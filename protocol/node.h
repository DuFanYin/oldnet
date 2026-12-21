// A node (spec/integrated/; docs/protocol.md, "A node: one loop"): one loop that reconciles. What comes in
// goes to one place: what it is told is joined, what a node says of itself replaces what it said before (by its
// echo), a value is put where it is missing. Then, from its state, the node does what it can now (settle: the spec's
// actions, in order) and asks for what it lacks. It keeps no sessions: no one is waited for by name, nothing is
// acknowledged; a question leaves no trace on the node asked but what it is asked to make, what it waits to have, and
// what waits for its link up. A value still missing is asked again, of the same node while it heard the ask and has or
// makes the value, else of another.
//
// Its state is nested by how long it lives: the process (its shard, what it loaded, what its storage holds, what it is
// told, what it heard of the others), the request (the request itself, its tokens, the coordinator's role), the attempt
// (the KV cache, the step being computed, the request's values). When an outer one changes, the inner is made anew,
// not emptied piece by piece. The compute side's answers carry the load epoch and the KV cache's version they were
// asked in: one of an earlier is not taken, so a new attempt or a new start may cut a step short at any time.
//
// It holds a request's coordinator role itself (TakeOver, StepDown): then it serves no shard, asks every node in turn,
// and decides (rules.h); everything the coordinator keeps is in what every node is told, so the next one in the order
// takes over with no handover.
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
#include "protocol/settings.h"

namespace protocol {

class Node {
public:
	Node(const Layout &l, const Settings &s, int id, NodeNetwork &n, ComputeSide &c, NodeStorage &st);
	Node(const Node &) = delete;
	Node &operator=(const Node &) = delete;
	const Layout &layout;
	const Settings &set;
	const int id;

	// ---- events. Each comes with the device's time t.
	// the process starts, in its life (Life: its storage's incarnation, one more than the last, and a draw of its own);
	// its storage holds these shards and checkpoints
	void start(uint64_t t, Life life, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed = {});
	void message(uint64_t t, int from, std::vector<char> &&bytes);
	void tick(uint64_t t);		// at least every tick_ns()
	uint64_t tick_ns() const { return ms_ns(set.tick_ms); }
	// the compute side's answers (ComputeSide)
	void partial_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
			 std::vector<char> &&partial, size_t own = 0);
	void sum_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, uint32_t allreduce,
		     std::vector<char> &&sum);
	void done(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step, StepResult &&result);
	void hidden_out(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t step,
			std::vector<char> &&hidden);
	void head_made(uint64_t t, uint32_t load_epoch, uint32_t request_id, int32_t step, std::vector<char> &&argmax);
	void kv_cache_lost(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version);
	void snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t n_past,
			    std::vector<char> &&blob);
	void loaded(uint64_t t, uint32_t load_epoch, bool ok);
	// the storage's answers (NodeStorage)
	void checkpoint_read_done(uint64_t t, uint32_t request_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data);
	void checkpoint_written(uint64_t t, uint32_t request_id, int32_t q, int32_t step);
	void shard_read_done(uint64_t t, int q, int r, bool ok, std::vector<char> &&data);
	void shard_written(uint64_t t, int q, int r);
	void rows_read_done(uint64_t t, uint32_t request_id, int g, int32_t step, bool ok, std::vector<char> &&data);

	// ---- what it is, as the simulation reads it
	const Told &told() const { return told_; }
	const Record &record() const { return rec_; }
	bool role() const { return run.role; }
	int32_t shard() const { return shard_; }
	bool shard_loaded() const { return loaded_ == shard_ && shard_ >= 0; }
	const std::map<int32_t, int32_t> &tokens() const { return run.tokens; }
	// What it did: the attempts it started as the coordinator, the shards it left for another, the coordinator's role
	// taken over; datagrams in and out, the bytes out; the pieces that came, and of them those of what it held or no
	// longer asked. Each named once, in NODE_COUNTS; each() gives every one with its name
#define NODE_COUNTS(X) X(recomputations) X(moves) X(take_overs) X(datagrams_in) X(datagrams_out) X(bytes_out) X(pieces_in) X(pieces_unused)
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
	uint64_t held_bytes() const;	// of values, what comes in pieces and what it serves
	std::string waits() const;	// what it waits for, on a line: its KV cache and step, what it asks and of whom it asked

private:
	NodeNetwork &net;
	ComputeSide &cmp;
	NodeStorage &store;
	Graph graph;
	Evidence ev;
	Counts counts_;
	uint64_t now = 0;
	Record rec_;		// what it says of itself, as of its last settle

	// ---- the process's (its life: Evidence::life)
	int32_t shard_ = -1;		// the shard it is on
	int32_t loaded_ = -1;		// the shard the compute side has loaded (-1: none)
	int32_t loading = -1;		// ... is loading
	uint32_t load_epoch = 0;
	std::set<int32_t> stored_shards;	// its storage's
	std::set<std::tuple<uint32_t, int32_t, int32_t>> checkpoints;	// its storage's, written: (request, shard, step)
	std::set<std::tuple<uint32_t, int32_t, int32_t>> putting;	// ... put, not yet written
	Told told_;
	std::map<int32_t, std::set<int32_t>> guests;	// by shard: the nodes on it not by their home
	struct Pulled {		// a shard's weights pulled into its storage, range by range
		int32_t q = -1;
		int32_t ranges = 0;
		std::set<int32_t> written, writing;
	};
	std::optional<Pulled> pulled;

	// what it makes or reads for others, by name: the head's part of a stage before the last, the tables' rows, a
	// checkpoint, a range of weights. Asked and not held, it is to be made (from: who asked, who holds what it is made
	// of); made, it is given to whoever asks, until no one has for a timeout
	struct Served {
		std::vector<char> bytes;
		bool made = false;
		bool making = false;	// read of its storage
		uint64_t used = 0;
		int32_t from = -1;
	};
	std::map<Name, Served> served;

	// ---- the request's
	struct Run {
		uint32_t request = 0;
		std::optional<Request> req;
		std::vector<char> req_bytes;
		RequestSteps steps;
		std::map<int32_t, int32_t> tokens;	// by step
		std::map<int32_t, std::vector<char>> token_bytes;
		int32_t tokens_to = 0;		// the first step from the prompt's last whose token it lacks (0: no request yet),
						// moved on as the request and the tokens come
		uint64_t told_at = 0;		// when it was told of the request (0: by the requester, as its coordinator)
		// the nodes heard holding its coordinator's role, until heard without it (believed until taken as absent): the
		// shard each would have it on (-1: none)
		std::map<int32_t, int32_t> coordinators;
		bool role = false;
		std::map<int32_t, int32_t> wishes;	// the coordinator's: node -> shard
		uint32_t poll_at = 0;			// the coordinator's turn through the nodes
		uint64_t poll_time = 0;			// ... the time its polls have reached
		bool heard_by_others = false;		// a node it hears believes a coordinator (others_hear: a poll period's)
	};
	Run run;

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
		std::map<Name, std::vector<char>> values;	// the request's values it holds
	};
	Work work;
	uint32_t version_counter = 0;

	// values coming in pieces
	struct Slot {
		uint32_t total = 0;
		std::vector<char> bytes;
		std::vector<bool> have;
		uint32_t missing = 0;
	};
	std::map<Name, Slot> coming;
	struct Asked {
		uint64_t at = 0;	// when last asked, or a piece last came (0: to be asked now)
		int32_t to = -1;	// the node it asks
		uint64_t since = 0;	// ... first asked: it heard the ask once it echoed a stamp of then or later
		uint32_t tries = 0;	// the nodes asked in turn
		uint32_t quiet = 0;	// asks since a piece last came: each waits twice as long as the one before
		uint32_t off = 0, len = 0;	// the window asked
	};
	std::map<Name, Asked> asked;	// what it wants and asked for
	// asks for what it lacks, answered once it holds it (made, taken or read), or dropped a timeout after they came: by
	// name, by asker, the window asked and when
	struct Awaited {
		uint32_t off = 0, len = 0;
		uint64_t at = 0;
		uint64_t echo = 0;	// the asker's echo in the ask
	};
	std::map<Name, std::map<int32_t, Awaited>> awaited;
	// its link up (Settings::up_mbit): the pieces it gives leave in the order given, no faster than the link takes them,
	// so that they wait here and not on the link, each as it was given (what it gives it holds until it left); a piece
	// given again while it waits keeps its place. A value of one piece goes twice, the second after what waits when the
	// first leaves: a loss costs the wait, not an ask again. What else it sends (asks, records, an answer with no
	// piece) goes at once
	struct Queued {
		int32_t to;
		Piece piece;
		bool again = false;	// the second
	};
	std::deque<Queued> outbox;
	std::set<std::tuple<int32_t, Name, uint32_t>> queued;
	uint64_t link_free = 0;		// when its link up has sent all it was given
	// the pieces that left, for a timeout: by asker and value, by offset, the stamp of the datagram and when it left the
	// link up as the node paces it (link_free once it was sent). A piece asked again by one whose ask echoes an earlier
	// stamp, less than two trips after it left, crossed the ask and is not given again; one asked by an ask that echoes it
	// or a later, or later than that, was lost
	struct Gave {
		uint64_t stamp, left;
	};
	std::map<std::pair<int32_t, Name>, std::map<uint32_t, Gave>> gave;

	// ---- node.cpp: what it does now
	void settle();
	void give_awaited();
	bool next();			// one action taken
	void new_request(bool from_requester);
	void follow();
	void drop_kv_cache();
	void request_over();
	bool load();
	bool take_kv_cache();
	bool save();
	bool compute_step();
	bool give_sums();
	void retain();
	bool spare() const;
	bool leave_ok() const;
	bool take_over_ok() const;
	bool others_hear() const;	// a node it hears believes a coordinator: it walks the nodes heard, once a poll period
	int32_t coordinator() const;	// the first in the order of the coordinators heard (-1: none)
	int32_t catch_up_target() const;
	Record make_record() const;
	bool has_input(int32_t i, StepJob &job) const;
	const std::vector<char> *held(const Name &n) const;
	std::optional<std::vector<char>> slice_held(const Name &n) const;	// a slice it holds, or cuts of what it holds
	AllreduceBytes round_bytes(int sg, uint8_t j, int32_t i) const;	// stage sg's partial sums of all-reduce j of step i
	bool sliced(int sg, uint8_t j, int32_t i) const;
	const std::vector<char> *snapshot_held(int32_t q, int32_t c) const;	// of any node's packing
	void put(const Name &n, std::vector<char> &&bytes);
	std::vector<int32_t> step_tokens(int32_t i) const;
	bool rows_tokens(int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const;
	void serve_made();
	int32_t order(int32_t x) const { return order_in(told_.request, x, layout.N); }
	std::vector<int32_t> preds() const;
	bool on_shard() const { return !run.role && shard_ >= 0; }
	int stage() const { return layout.stage(shard_); }

	// ---- node_talk.cpp: datagrams
	void hear(Datagram &&d);
	void take(Piece &&p);
	void answer(const Datagram &d);
	void give(int32_t to, const Ask &a, const std::vector<char> &bytes, uint64_t echo);
	void drain();			// what waits for its link up: as much as it takes by the next tick
	void make_for(const Name &n, int32_t from);	// asked of it and not held: made or read for whoever asks next
	uint64_t send(int32_t to, Datagram &&d);	// its stamp's clock: the time, each datagram's later than the one before
	uint64_t stamped = 0;
	Datagram head_to(int32_t to) const;
	struct Want {
		Name name;		// a snapshot's of by -1: of any node's packing
		int32_t hint = -1;	// a node that holds it, likely
	};
	std::vector<Want> wants() const;
	void want(std::vector<Want> &out, const Name &n, int32_t hint = -1) const;
	void want_sum(std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const;
	void want_round(std::vector<Want> &out, int sg, uint8_t j, int32_t i) const;
	int32_t target(const Want &w, uint32_t tries) const;
	uint32_t place() const;	// its place among its stage's nodes: whom of several alike it asks
	void ask();
	bool sticks(const Name &n, const Asked &a) const;	// asked again of the node asked last
	// x holds n by what it said (e: its entry): a node by its record (Graph::holds), the requester the request and the
	// tokens it collected
	bool holds(int32_t x, const Entry &e, const Name &n) const;
	void probe();
	void coordinate();
	void decide();			// the coordinator's decisions, once a poll period: they walk every node's record
	void poll(int32_t x);
	std::vector<std::pair<int32_t, Record>> believed() const;
	std::vector<Guest> guests_for(int32_t x) const;
	void note_shard(int32_t x, int32_t q, bool role);
	uint64_t period_at = 0;
	uint32_t probe_turn = 0;
};

}	// namespace protocol
