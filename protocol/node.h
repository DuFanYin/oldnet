// A node (spec/integrated/, spec/lanes/; docs/protocol.md, "A node: one loop"): one loop that reconciles. What comes in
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
// the process and waits until every lane lets it (spare, leave_ok); the rest is each lane's own, as if it were alone.
//
// It holds the coordinator's role itself (TakeOver, StepDown), for every request and between them: then it serves no
// shard, asks every node in turn, admits requests into the lanes and decides (rules.h); everything the coordinator keeps
// is in what every node is told, so the next one in the order takes over with no handover.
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

#include "protocol/checkpoints.h"
#include "protocol/datagram.h"
#include "protocol/evidence.h"
#include "protocol/fetch.h"
#include "protocol/give.h"
#include "protocol/graph.h"
#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/peers.h"
#include "protocol/request_steps.h"
#include "protocol/residence.h"
#include "protocol/role.h"
#include "protocol/rules.h"
#include "protocol/settings.h"
#include "protocol/uplink.h"
#include "protocol/values.h"

namespace protocol {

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
	// One input (protocol/io.h): a datagram came; it is time (its tick, at least every tick_ns(); or its link up is to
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
	bool role() const { return role_.has_value(); }
	int32_t shard() const { return res.shard; }
	bool shard_loaded() const { return res.ready(); }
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
	bool leaving() const { return wished() != res.shard; }
	// What it did: the attempts it started as the coordinator, the requests it admitted, the checkpoints it completed, the
	// shards it left for another, the coordinator's role taken over; datagrams in and out, the bytes out; the pieces that
	// came, and of them those of what it held or no longer asked. Each named once, in NODE_COUNTS; each() gives every one
	// with its name
#define NODE_COUNTS(X) \
	X(recomputations) X(admissions) X(checkpoints_completed) X(moves) X(take_overs) X(datagrams_in) X(datagrams_out) X(bytes_out) X(pieces_in) X(pieces_unused)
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
	uint64_t held_bytes() const;	// of the values it holds whole and of what comes in pieces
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

	// ---- values on their way. One of a request is in the tables of the request's run, one of a shard's weights in the
	// process's: where a value goes follows from its name, and what is of no request here has nowhere to go
	// ---- the process's (its life: Evidence::life)
	Residence res;			// its shard, that shard's weights, and what its storage holds
	CheckpointsFound checkpoints_found;	// its storage's as the process started, of no run of this process yet
	Fetch weights_in;		// the ranges of the weights or the tables it pulls (Residence::lacked), asked of others
	Give weights_out;		// ranges of the weights and the tables its storage holds, asked by others
	Values weights_read{ true };	// ... those read of it, held while they are asked for
	uint32_t run_counter = 0, version_counter = 0;
	// the coordinator's role, while it holds it
	std::optional<Role> role_;

	// ---- the attempt's
	struct Step {
		int32_t i = 0;
		Recipe recipe;			// of the step on its shard: the same as long as the step is
		bool running = true;		// the compute side has it (until its next all-reduce or its end)
		int waiting = -1;		// the all-reduce it waits at (-1: none)
		int round = -1;			// the last all-reduce whose part it made (-1: none yet)
		bool handed = false;		// what its stage hands on of the step is made
		int slicing = -1;		// the all-reduce whose slice it gave the compute side, the sum's slice to come back
		std::vector<char> head_own;	// at the head's all-reduce: its own best, before the gathered ones
	};
	// The request's KV cache on this node: one at a time, of the node's shard and the run's attempt. When it is let go of
	// (drop_kv_cache) another is made in its place, whole: none held, no step, nothing asked of the compute side or the
	// storage for it, and a version of its own, which the compute side's answers carry
	struct KvCache {
		// of this version, none held; or one taken, after step `at`
		explicit KvCache(uint32_t version = 0, int32_t at = NONE) : version(version), cache(at), since(at) {}
		uint32_t version;
		int32_t cache, since;		// the step it is after (NONE: none held); the step it was taken at
		std::optional<Step> step;
		// since when the compute side has no step of it: none begun, or the step waits at an all-reduce (0: it has
		// one). What the step is stopped for holds the node up from then (settle)
		uint64_t stopped_at = 0;
		bool snapshotting = false;
		int32_t reading = NONE;		// the step of a checkpoint read of its storage, to take
		// its shard's KV cache farther on would come too late to go on from (Node::worth_taking), so none is asked for:
		// judged of this KV cache once, and of the next anew
		bool too_late = false;
	};
	// What the run has of one attempt: made anew, whole, when it comes to another (follow)
	struct Work {
		Work(const Attempt &attempt, uint32_t version) : attempt(attempt), kv(version) {}
		Attempt attempt;
		// what it made in the attempt with the KV caches it let go of (drop_kv_cache), while any of it is kept: its
		// record tells it (LaneRecord::made), and the values are held as those of its KV cache are
		std::vector<Made> made;
		KvCache kv;
	};

	// From when a value lacked holds the node up: from when it is asked for; from when its KV cache's computation
	// stopped for it (KvCache::stopped_at: the all-reduce its step waits at, what its next step begins with while none
	// runs); or not yet, asked ahead of the step that takes it, so that it is on its way when the step comes to it
	enum class HoldsUp : uint8_t { asked, stopped, not_yet };
	struct Want {
		Name name;
		int32_t hint = -1;	// wanted to make what another asked for: who asked, a node that holds it, likely
		// a sum wanted beside its parts, which nodes that are there are to make soon: asked only of a node that holds
		// it, and only once one has held it for a poll period (ask_for)
		bool lazy = false;
		HoldsUp holds_up = HoldsUp::asked;	// (its need's)
		bool operator==(const Want &) const = default;
	};
	// What a lane's run needs, by its own place and the process's alone (needs), in the order it is asked for: the request
	// itself; else what its jobs for others are made of, the checkpoints of other shards it keeps, the KV cache it is to
	// take, each all-reduce of the step it computes, and of each of its next steps what the step begins with, the stage
	// before's handoff and its rows. A need says nothing of where what it lacks comes from
	struct Need {
		enum class Of : uint8_t { request, jobs, copies, kv_cache, round, value } of = Of::value;
		int32_t step = NONE;	// round: the step
		Round round;		// round: the all-reduce
		Name name;		// value: the one name (what a step begins with, its rows)
		HoldsUp holds_up = HoldsUp::asked;
	};
	// The names each need is asked by (routes), kept from one settling to the next. Which needs there are follows from
	// the lane's own state and the process's (Key): other than it was, they are laid out anew. What a need is asked by
	// follows besides from which values are held, which are coming, and what is heard of the nodes that may give them (a
	// sum comes of a node that holds it, or of its parts): it is made anew when one of those it reads is other
	// (wants_kept), and only then
	struct Wanted {
		struct Routed {
			Need need;
			std::vector<Want> wants;	// as last made
			bool stale = true;		// ... to be made anew
		};
		struct Key {
			bool request = false;		// it has the request
			int32_t shard = -1, loaded = -1;
			bool role = false;
			Told told;
			int32_t cache = NONE, step = NONE;	// its KV cache; the step it computes (NONE: none)
			int waiting = -1;			// ... the all-reduce that step waits at (-1: none)
			bool too_late = false;			// KvCache::too_late
			uint64_t jobs = 0, stored = 0, placed = 0;	// Give::jobs_changed, Checkpoints::changes, Node::placed
			bool operator==(const Key &) const = default;
		};
		std::optional<Key> key;		// what the needs are laid out by (none: not yet)
		std::vector<Routed> needs;
		std::vector<Want> all;		// the needs' wants one after another, each name once
		bool same = false;		// ... as it was the time before (wants_kept)
	};

	// ---- a request's run: from when it is told of its admission until it is told the request is done, or of the lane's next
	struct Run {
		RunId id;
		std::optional<Request> req;	// the request it holds, read
		RequestSteps steps;
		std::map<int32_t, int32_t> tokens;	// by step: the tokens it holds, read
		int32_t tokens_to = 0;		// the first step from the prompt's last whose token it lacks (0: no request yet),
						// moved on as the request and the tokens come
		Values values{ true };		// the request's values it holds whole: a step's, and what it made for who asked
		// ... and its snapshots: of a checkpoint's step or of a KV cache as a node of the shard had it, packed here, read of
		// its storage or taken of another. They are the run's, not an attempt's: one that waits for the storage, or is
		// the next attempt's start, outlives the attempt it was packed in (follow drops a step's values, and none of these).
		// Each stays while it is for something (Node::snapshot_needed)
		Values snapshots{ true };
		// where a value of the name is held: the one place that says which of the two
		Values &holding(const Name &n) { return n.kind == Kind::snapshot ? snapshots : values; }
		const Values &holding(const Name &n) const { return n.kind == Kind::snapshot ? snapshots : values; }
		std::vector<Name> held_changed;	// those whose being held changed since it last settled, taken as it settles
		// how many bytes a snapshot of the shard is, as one last came or was packed (0: none seen): what taking one
		// costs is known before it is asked for
		int32_t snapshot_of = -1;
		uint32_t snapshot_bytes = 0;
		// How fast the low watermark moves, as it is told: the steps it moved in the last Timing::pace_periods poll
		// periods, counted at the node's poll period (-1: not yet known, of this attempt)
		struct Pace {
			Attempt attempt;
			int32_t from = NONE;	// the low watermark as the count began
			int periods = 0;	// ... the poll periods since
			int32_t steps = -1;
		} pace;
		// The head's part being made for others: the step, and the load epoch it was asked in. Of no KV cache and of no
		// attempt (its input is named by the request and the step alone), so letting go of a KV cache leaves it; of the
		// weights loaded then, so another load ends it with no word (the compute side answers nothing asked before a load)
		struct Heading {
			uint32_t epoch = 0;
			int32_t step = NONE;
		} heading;
		// what the step's values were last gone through by, for those kept no more (retain)
		struct Retained {
			int32_t lo, shard, since, cache;
			uint64_t values;	// Values::count
			bool operator==(const Retained &) const = default;
		};
		std::optional<Retained> retained;
		Fetch in{ true };
		// what its asks' candidates are kept by, of the lane's own and the process's; and the count of its changes
		struct AskedBy {
			Told told;
			int32_t shard;
			bool role;
			uint64_t placed;
			bool operator==(const AskedBy &) const = default;
		};
		std::optional<AskedBy> asked_by;
		uint64_t asked_serial = 0;
		Wanted wanted;
		Give out;
		Work work;
		Checkpoints cps;	// its checkpoints in the node's storage: dropped with it (tell)
		Run(const RunId &id, int32_t lane, const Admission &admission, const Attempt &attempt, uint32_t version)
			: id(id), work(attempt, version), cps(lane, admission)
		{
		}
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

	// ---- node.cpp: the process
	void hear(Datagram &&d);
	void hear_requester(const Section &s);	// what a requester says of its request, whatever lane it is in
	void note_made(int32_t x);
	void forget_requesters();
	void probe();
	void ask_about_itself(int32_t x);		// x asked of itself: what it says comes back (the coordinator's: its poll)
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
	void hear_told(Lane &l, const Told &t);	// ... as another says it
	void drop_kv_caches();
	bool keeps_kv_cache() const;	// of any lane
	void retain();
	bool load();
	bool ranks_before(int32_t x, const LaneRecord &r, const Lane &l) const;
	bool spare() const;
	bool leave_ok() const;
	bool take_over_ok() const;
	int32_t wished() const;		// the shard that one would have it on (its own: none other)
	const LaneRecord *fresh_record(int32_t x, const Lane &l) const;	// node x's, of the lane's request (at_start: x is not told of it)
	Lane *lane_of_run(uint32_t run_no);	// (none: the run is over)
	// The lane of the run a compute side's answer is of, by its ticket, if the answer is of the node's state still: its
	// shard's weights loaded as they were and the run not over (run); the run's KV cache that very one (kv_cache); the
	// step it computes that very step (step). The one place an answer is judged by what it was asked in
	enum class Of : uint8_t { run, kv_cache, step };
	Lane *lane_of(const Ticket &t, Of of);
	// ---- the inputs, each where what it brings belongs
	void message(int from, std::vector<char> &&bytes);
	void tick();
	void partial_out(const Ticket &of, uint32_t allreduce, std::vector<char> &&partial);
	void sum_out(const Ticket &of, uint32_t allreduce, std::vector<char> &&sum);
	void hidden_out(const Ticket &of, std::vector<char> &&hidden);
	void done(const Ticket &of, StepResult &&result);
	void head_made(const Ticket &of, std::vector<char> &&best);
	void kv_cache_lost(const Ticket &of);
	void snapshot_ready(const Ticket &of, std::vector<char> &&blob);
	void loaded(uint32_t load_epoch, bool ok);
	void checkpoint_read_done(const CheckpointId &c, bool ok, std::vector<char> &&data);
	void checkpoint_written(const CheckpointId &c);
	void range_read_done(const Name &range, bool ok, std::vector<char> &&data);
	void range_written(const Name &range);
	void rows_read_done(uint32_t run_no, int g, int32_t step, bool ok, std::vector<char> &&data);
	Lane *lane_of(const CheckpointId &c);	// ... the run the checkpoint is of
	int lane_of(const RequestId &r) const;	// a lane with a run of the request (-1: none)
	bool on_shard() const { return !role_ && res.shard >= 0; }
	int stage() const { return layout.stage(res.shard); }
	uint64_t period_at = 0;

	// ---- node_run.cpp: a request's run in a lane
	LaneRecord make_record(const Lane &l) const;
	LaneRecord work_record(const Lane &l) const;	// ... the half that says of its work: what a step's value is held by
	std::vector<Need> needs(const Lane &l) const;
	bool next_in(Lane &l);
	bool follow(Lane &l);
	void drop_kv_cache(Lane &l);
	Name name_held(const Lane &l, const Name &n) const;	// the name the lane's run holds a value by
	const std::vector<char> *held(const Lane &l, const Name &n) const;
	Values::Bytes to_give(const Lane &l, const Name &n) const;	// its bytes, shared; a slice it does not hold, cut of the whole
	AllreduceBytes round_bytes(const Lane &l, int sg, uint8_t j, int32_t i) const;	// stage sg's partial sums of all-reduce j of step i
	Recipe recipe(const Lane &l, int32_t i) const;	// of step i of the lane's request on its shard (Graph::recipe)
	void put(Lane &l, const Name &n, std::vector<char> &&bytes);
	std::vector<int32_t> step_tokens(const Lane &l, int32_t i) const;
	bool rows_tokens(const Lane &l, int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const;
	void retain(Lane &l);

	// ---- node_checkpoints.cpp: a run's snapshots, from when one is packed, read or taken until it is for nothing: the
	// KV cache a node starts from, the checkpoints in its storage, and those of other shards it keeps
	const std::vector<char> *snapshot_held(const Lane &l, int32_t q, int32_t c) const;	// whole, in its memory
	bool stores(const Lane &l, int32_t q, int32_t step) const;	// its storage, the request's checkpoint of shard q
	bool read_back(const Lane &l, const Name &n) const;	// ... holds it, or is writing it: it is read again when asked for
	int32_t packed(const Lane &l) const;	// LaneRecord::packed
	void told_stored(const Lane &l, LaneRecord &r) const;	// LaneRecord::stored
	// the KV cache it is to take: after this step (NONE: none, it goes on by computing or waits); behind: to catch up
	struct KvCacheChoice {
		int32_t step = NONE;
		bool behind = false;
	};
	KvCacheChoice kv_cache_to_take(const Lane &l) const;
	bool take_kv_cache(Lane &l);
	bool save(Lane &l);
	bool checkpoint_to_store(const Lane &l, int32_t q, int32_t c) const;
	void store_snapshots(Lane &l);
	bool snapshot_needed(const Lane &l, const Name &n, const Values::Held &s) const;
	void pace(Lane &l);	// Run::pace, at a poll period
	// a shard's checkpoints kept off it, by the nodes whose storage holds its weights (Terms::checkpoint_copies)
	bool keeps_copies_of(int32_t q) const;	// of shard q's checkpoints
	std::vector<int32_t> copied_steps(const Lane &l) const;	// ... those of these steps
	void want_copies(const Lane &l, std::vector<Want> &out) const;

	// ---- node_catch_up.cpp: CatchUp, a node left behind takes its shard's KV cache farther on (Settings::catch_up)
	int32_t kv_cache_to_catch_up(const Lane &l) const;	// the one it takes to catch up: after this step (NONE: none)
	bool worth_taking(const Lane &l, int32_t j) const;	// ... one it lacks: whole here, it is still to go on from

	bool has_input(const Lane &l, int32_t i, const Recipe &r, StepJob &job) const;	// (r: the step's recipe)
	bool compute_step(Lane &l);
	bool give_sums(Lane &l);

	// ---- node_fetch.cpp: what it lacks, and takes of others
	std::vector<Want> wants(const Lane &l) const;
	std::vector<Want> list_wants(const Lane &l) const;
	std::vector<Want> routes(const Lane &l, const Need &g) const;
	bool reads_value(const Need &g, const Name &n) const;	// whether n is held, or coming
	bool reads_node(const Need &g, int32_t x) const;	// what is heard of node x
	const std::vector<Want> &wants_kept(Lane &l, const std::vector<Peers::Changed> &heard);
	void want(const Lane &l, std::vector<Want> &out, const Name &n, int32_t hint = -1) const;
	bool giver_known(const Lane &l, const Name &n) const;
	void want_sum(const Lane &l, std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const;
	void want_round(const Lane &l, std::vector<Want> &out, const Round &a) const;
	std::vector<int32_t> candidates(const Want &w, const Lane *l) const;
	int32_t giver(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Lane *l, int32_t own) const;
	// Of whom a value it lacks is asked now, by what is heard of its candidates (a.xs, a.own: set here) and by where its
	// ask was left: one that gives it (giver), else one that is to make it (maker_to_ask), else the next in turn. turn:
	// its place (place())
	struct Whom {
		int32_t x = -1;		// the node (-1: none to ask now)
		bool taken = false;	// ... gives it: it holds it
		bool with_maker = false;	// ... is to make it: the ask is left with it
		bool operator==(const Whom &) const = default;
	};
	Whom whom(const Want &w, Asked &a, const Lane *l, uint32_t turn) const;
	Whom whom_anew(const Want &w, Asked &a, const Lane *l, uint32_t turn) const;	// ... by the evidence as it is, nothing kept
	Whom of_its_pieces(Whom d, const Asked &a) const;
	uint32_t place() const;	// its place among its stage's nodes: whom of several alike it asks
	// what x says of n (e: its entry; l: the lane n's request is in, none for weights): a node by its record (Graph), a
	// requester its request and the tokens it collected
	std::pair<int, int32_t> gives(int32_t x, const Entry &e, const Name &n, const Lane *l) const;
	bool holds(int32_t x, const Entry &e, const Name &n, const Lane *l) const;
	void expect_made_with(Lane &l, const Name &n);	// what was made with n and is lacked: late a moment after
	void ask();
	// What one settling asks (ask): the datagrams, by the node asked. And of the asks that wait at a node that is to make
	// the value (Settings::asked_once): those said to it now; those that wait there with nothing new to say, which go with
	// whatever is said to that node, so that a datagram which says an ask to a maker names all that waits there (to be
	// made: a value of which a piece came waits no more, and is asked for by its pieces); the nodes whose asks took more
	// than one datagram (no one of them names all)
	struct AsksOut {
		struct Asking {
			Fetch *fetch;
			int lane;	// (-1: of no lane)
		};
		std::map<int32_t, Datagram> out;
		std::vector<std::pair<int32_t, Asked *>> said;
		std::vector<Asking> asking;		// what was asked for this time, in that order
		std::set<const Asked *> windows;	// the asks said this time by their windows: those do not go again with what waits
		std::set<int32_t> split;
	};
	Datagram &ask_datagram(AsksOut &o, int32_t x, int lane);
	// same: ws is what f was last asked for (Fetch::listed)
	void ask_for(Fetch &f, const std::vector<Want> &ws, bool same, const Lane *l, AsksOut &o);
	void ask_waiting(AsksOut &o);
	bool take(const Piece &p, int32_t from);	// whether it is to settle for it

	// ---- node_give.cpp: what others ask of it
	void answer(const Datagram &d);
	bool makes_on_demand(const Lane &l, const Name &n) const;	// asked of it and not held, it makes or reads it for who asks
	void make_for(Lane &l, const Name &n, int32_t from);
	void drain();			// what waits for its link up: as much as it takes by the next tick
	void serve_made(Lane &l);
	void serve_weights();
	void expire(Give &g, Values &v) const;
	void made_for(Give &g, Values &v, const Name &n, std::vector<char> &&bytes, uint64_t used);
	void not_made_for(Give &g, Values &v, const Name &n, const uint64_t *used);

	// ---- node_slices.cpp: all-reduces in slices (Terms::allreduce_slices)
	bool sliced(const Lane &l, int sg, uint8_t j, int32_t i) const;
	std::optional<std::vector<char>> slice_held(const Lane &l, const Name &n) const;	// a slice it holds, or cuts of what it holds
	void want_slices(const Lane &l, std::vector<Want> &out, const Round &a) const;
	bool give_slices(Lane &l, const Round &a);

	// ---- node_subscribe.cpp: asks kept by the node that is to make what is asked (Settings::asks_kept)
	bool makes(int32_t x, const Entry &e, const Name &n, const Lane *l, bool soon = false) const;
	int maker(int32_t x, const Entry &e, const Name &n, const Lane *l) const;
	int32_t maker_to_ask(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Lane *l, int32_t own, uint64_t since) const;
	bool maker_known(const Lane &l, const Name &n, bool soon = false) const;
	bool own_makes_soon(const Want &w, const Asked &a, const Lane *l) const;
	bool will_have(const Lane &l, const Name &n) const;
	void keep_ask(Give &g, const Lane *l, const Name &n, int32_t from, const Awaited &w);
	// held_changed: the names whose being held changed since it last settled
	void give_awaited(Give &g, const std::vector<Name> &held_changed, const Lane *l);

	// ---- node_coordinator.cpp: the coordinator's role, while it holds it
	Datagram tells(int32_t x, int first);
	void poll(int32_t x);
	void coordinate();
	std::vector<Believed> believed(const Lane &l) const;
	void decide();			// its decisions, once a poll period: they walk every node's record
	void decide_on(Lane &l);
	bool admit();
};

}	// namespace protocol
