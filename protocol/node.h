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
	const bool verify;	// what it keeps from one settling to the next is made anew each time and compared (Settings::verify)
	const int id;

	// ---- events. Each comes with the device's time t.
	// the process starts, in its life (Life: its storage's incarnation, one more than the last, and a draw of its own);
	// its storage holds these shards and checkpoints
	void start(uint64_t t, Life life, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed = {});
	void message(uint64_t t, int from, std::vector<char> &&bytes);
	void tick(uint64_t t);		// at least every tick_ns()
	uint64_t tick_ns() const { return times.tick; }
	// Its link up: when it is to be called for it before its next tick (0: not before), and that call. What waits there
	// that no step waits for (a snapshot's pieces, a shard's weights') is handed to the link only as it comes free, so
	// who drives the node calls it then, Timing::late after at most (Uplink::wanted_at); the call makes nothing else go on
	uint64_t link_free_at() const { return up.wanted_at(); }
	void link_free(uint64_t t);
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
		// a parity that came with more than one of its pieces missing (some may be on their way still), the latest: once
		// all but one of them came, that one is made of it
		std::optional<Piece> parity;
	};
	struct Fetch;
	struct Asked {
		int32_t to = -1;	// the node it asks
		uint64_t lacked_since = 0;	// when it began to lack it
		uint64_t probed_at = 0;	// ... last asked another candidate of itself, the ask waiting at a node that is to make it
		uint32_t off = 0, len = 0;	// the window asked
		// What each of its candidates is to the name, as it was heard when that was made (Node::whom): one is made anew
		// when what is heard of its node changed since (Node::heard_serial), all of them when what the lane is told,
		// the shard or the graph's tables did (Run::asked_serial)
		struct Known {
			int32_t x;
			uint32_t serial;	// the node's heard_serial then
			bool answers;		// it answers, and says of the lane (Evidence::answering_on)
			bool silent;		// it does not, and is not quiet
			std::pair<int, int32_t> gives;	// Node::gives
			int maker;		// Node::maker
		};
		std::vector<int32_t> xs;	// its candidates, as it was last looked at
		std::vector<Known> known;	// ... each (none: not kept, made each time)
		int32_t own = -1;		// its asker's counterpart then
		uint64_t known_by = 0;		// the lane's asked_serial then (0: none kept)
		uint64_t at() const { return at_; }	// when last asked, or a piece last came (0: to be asked now)
		uint32_t place() const { return place_; }	// its name's place in the list of what is wanted (Fetch::listed)

	private:
		friend struct Fetch;	// which keeps those asked by when, and each at its name's place
		uint64_t at_ = 0;
		uint32_t place_ = 0;
		std::list<Asked *>::iterator turn;	// its place in Fetch::by_when
	};
	// What it lacks: what it wants, each name asked for, and of that what is coming in pieces. What is wanted is listed
	// when it is other than it was (list); a name is looked at when it is to be asked: at once, and again a while after
	// it was last asked or a piece of it last came (due)
	struct Fetch {
		std::map<Name, Slot> coming;	// each of a name asked (a snapshot's: the one node's it is asked of)
		std::map<Name, Asked> asked;	// of each name listed (but one whose value came whole since: relist)
		std::vector<Name> listed;	// what is wanted, as it was last listed
		bool relist = true;		// a name listed is asked for no more: its value came whole. Listed again, it is asked anew
		// notes: it says of which names pieces began to come or come no more (noted), to an owner that takes the list
		// each time it settles
		explicit Fetch(bool notes = false) : notes(notes) {}
		Fetch(Fetch &&) = default;	// (by_when points into asked: moved, never copied)
		Fetch &operator=(Fetch &&) = default;
		bool notes;
		std::vector<Name> noted;
		// What is wanted is these names: one wanted no more is asked no more, and its pieces go; one wanted anew is to be
		// asked now. Called when they are other than listed, or relist says so
		void list(std::vector<Name> names);
		// a is asked, or a piece of it came, at `at`, never earlier than any before (0: it is to be asked now)
		void asked_at(Asked &a, uint64_t at)
		{
			a.at_ = at;
			by_when.splice(at != 0 ? by_when.end() : by_when.begin(), by_when, a.turn);
		}
		// those to ask now, in the list's order: to be asked now, or last asked `again` ago or longer
		std::vector<Asked *> due(uint64_t now, uint64_t again) const;

	private:
		std::list<Asked *> by_when;	// those asked: first those to be asked now, then by when each was last asked, the earliest first

	public:
		Slot &comes(const Name &n)	// the pieces of n as they come: begun if none came yet
		{
			const auto [it, first] = coming.try_emplace(n);
			if (first && notes)
				noted.push_back(n);
			return it->second;
		}
		template <class Gone> void comes_no_more(Gone &&gone)	// of the names `gone` says
		{
			std::erase_if(coming, [&](const auto &kv) {
				const bool goes = gone(kv);
				if (goes && notes)
					noted.push_back(kv.first);
				return goes;
			});
		}
		// a piece of a value it asked for: false, not one, or it came before; whole: the value, once every piece came
		bool take(const Piece &p, uint64_t now, std::optional<std::vector<char>> &whole);
		// A parity (Piece::parity) is the one piece missing of its run, as if that piece came; with none missing it is
		// nothing (false), with several it is kept (Slot::parity). A window half come is asked on at once, the rest and
		// as much again; last_once: but not a value's last window, which has nothing past it to ask for
		// (Settings::last_window_once)
		uint64_t held_bytes() const;
	};
	// What it is to make or read for others, by name: the head's part of a stage before the last, the tables' rows, a
	// checkpoint, a range of weights. Asked and not held, it is to be made; made, it is a value it holds (Values, kept
	// while it is asked for) and this goes
	struct Job {
		bool making = false;	// it is being read of its storage
		uint64_t used = 0;	// when it was last asked for
		int32_t from = -1;	// who asked, who holds what it is made of
	};
	// an ask for what it lacks and makes (will_have), answered once it holds it (made or read), or dropped a timeout after
	// it came or once it makes it no more: the window asked and when
	struct Awaited {
		uint32_t off = 0, len = 0;
		uint64_t at = 0;
		uint64_t echo = 0;	// the asker's echo in the ask
	};
	// What others ask of it. What goes of it by time alone (a job, a value made, an ask kept: each a timeout after it was
	// last asked for) is looked for when the earliest of them may have gone, not each time: by a time none was used
	// before, which is no later than the earliest and is that once all were looked at
	struct Give {
		static constexpr uint64_t none = ~0ull;
		std::map<Name, Job> jobs;
		uint64_t jobs_changed = 0;	// counts the changes of which jobs there are, whether each is being read, and for whom
		std::map<Name, std::map<int32_t, Awaited>> awaited;	// by asker
		uint64_t used_since = 0;	// no job that waits to be made, and no value made, was last asked for before this (none: there is none)
		uint64_t kept_since = 0;	// no ask kept came before this
		// a job that waits to be made, or a value made, was last asked for at `at`
		void used(uint64_t at) { used_since = std::min(used_since, at); }
		// an ask is kept: of `from`, for n
		void keep(const Name &n, int32_t from, const Awaited &w)
		{
			awaited[n][from] = w;
			kept_since = std::min(kept_since, w.at);
		}
		static bool gone_by(uint64_t since, uint64_t now, uint64_t timeout) { return since <= now && now - since > timeout; }
		// What the asks kept were last looked at by, all of them: what says whether it is to have a value it lacks
		// (will_have)
		struct WillHave {
			int32_t shard;
			bool loaded, role, request;
			LaneRecord rec;
			Told told;
			uint64_t stored, placed;
			bool operator==(const WillHave &) const = default;
		};
		std::optional<WillHave> will_have;
	};

	// ---- the process's (its life: Evidence::life)
	int32_t shard_ = -1;		// the shard it is on
	int32_t loaded_ = -1;		// the shard the compute side has loaded (-1: none)
	int32_t loading = -1;		// ... is loading
	uint32_t load_epoch = 0;
	std::set<int32_t> stored_shards;	// its storage's
	std::set<CheckpointId> checkpoints;	// its storage's, written
	std::set<CheckpointId> putting;		// ... put, not yet written
	uint64_t stored_changed = 0;		// counts the changes of those two
	uint64_t placed = 0;			// ... and of who is on which shard as the graph has it (Graph::place)
	// the nodes of which what is heard changed since it last settled, as they said it (Evidence::heard) or as the
	// absences were forgotten; those that turned by time alone come with them as it settles (Evidence::turned)
	// (of what: of every lane, lane -1; or of one lane, and there the steps whose parts and sums it may hold or make
	// otherwise, Graph::steps_other)
	struct HeardChanged {
		int32_t x;
		int lane = -1;
		Steps steps = Steps::all();
	};
	std::vector<HeardChanged> heard_changed;
	std::vector<uint32_t> heard_serial;	// by node: counts those changes, as it settles (what is kept of a node's word is made anew past it)
	struct Pulled {		// a shard's weights pulled into its storage, range by range
		int32_t q = -1;
		int32_t ranges = 0;
		std::set<int32_t> written, writing;
	};
	std::optional<Pulled> pulled;
	Fetch weights_in;		// ... their ranges, asked of others
	Give weights_out;		// ranges of the shards its storage holds, asked by others
	Values weights_read{ true };	// ... those read of it, held while they are asked for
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
		Recipe recipe;			// of the step on its shard: the same as long as the step is
		bool running = true;		// the compute side has it (until its next all-reduce or its end)
		int waiting = -1;		// the all-reduce it waits at (-1: none)
		int round = -1;			// the last all-reduce whose part it made (-1: none yet)
		bool handed = false;		// what its stage hands on of the step is made
		int slicing = -1;		// the all-reduce whose slice it gave the compute side, the sum's slice to come back
		std::vector<char> head_own;	// at the head's all-reduce: its own best, before the gathered ones
	};
	struct Work {
		Attempt attempt;
		int32_t cache = NONE, since = NONE;
		// what it made in the attempt with the KV caches it let go of (drop_kv_cache), while any of it is kept: its
		// record tells it (LaneRecord::made), and the values are held as those of its KV cache are
		std::vector<Made> made;
		uint32_t version = 0;
		std::optional<Step> step;
		bool snapshotting = false;
		int32_t reading = NONE;		// the step of a checkpoint read of its storage, to take
		int32_t heading = NONE;		// the step of the head's part being made for others
	};

	struct Want {
		Name name;		// a snapshot's of by -1: of any node's; one packed of a KV cache as it is, of no step
		int32_t hint = -1;	// wanted to make what another asked for: who asked, a node that holds it, likely
		bool operator==(const Want &) const = default;
	};
	// What a lane's run wants (wants), kept from one settling to the next. The names come in groups, in the order they
	// are asked for: the request itself; else what its jobs for others are made of, the checkpoints of other shards it
	// keeps, the KV cache it is to take, each all-reduce of the step it computes, and of each of its next steps what the
	// step begins with, the stage before's handoff and its rows. Which groups there are follows from the lane's own
	// state and the process's (Key): other than it was, they are laid out anew. What a group wants follows besides from
	// which values are held, which are coming, and what is heard of the nodes that may give them: a group is made anew
	// when one of those it reads is other (wants_kept), and only then
	struct Wanted {
		struct Group {
			enum class Of : uint8_t { request, jobs, copies, kv_cache, round, value } of = Of::value;
			int32_t step = NONE;		// round: the step
			Round round;			// round: the all-reduce
			Name name;			// value: the one name (what a step begins with, its rows)
			std::vector<Want> wants;	// as last made
			bool stale = true;		// ... to be made anew
		};
		struct Key {
			bool request = false;		// it has the request
			int32_t shard = -1, loaded = -1;
			bool role = false;
			Told told;
			int32_t cache = NONE, step = NONE;	// its KV cache; the step it computes (NONE: none)
			uint64_t jobs = 0, stored = 0, placed = 0;	// Give::jobs_changed, Node::stored_changed, Node::placed
			bool operator==(const Key &) const = default;
		};
		std::optional<Key> key;		// what the groups are laid out by (none: not yet)
		std::vector<Group> groups;
		std::vector<Want> all;		// the groups' wants one after another, each name once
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
		Values values{ true };		// the request's values it holds whole
		std::vector<Name> held_changed;	// ... those whose being held changed since it last settled, taken as it settles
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
	void note_shard(int32_t x, int32_t q, bool role);
	void note_made(int32_t x);
	void forget_requesters();
	void probe();
	uint32_t probe_turn = 0;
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

		int32_t hint = -1;	// a node that holds it, likely
	// ---- node_run.cpp: a request's run in a lane
	LaneRecord make_record(const Lane &l) const;
	LaneRecord work_record(const Lane &l) const;	// ... the half that says of its work: what a step's value is held by
	bool next_in(Lane &l);
	bool follow(Lane &l);
	void drop_kv_cache(Lane &l);
	Name name_held(const Lane &l, const Name &n) const;	// the name the lane's run holds a value by
	const std::vector<char> *held(const Lane &l, const Name &n) const;
	Values::Bytes to_give(const Lane &l, const Name &n) const;	// its bytes, shared; a slice it does not hold, cut of the whole
	AllreduceBytes round_bytes(const Lane &l, int sg, uint8_t j, int32_t i) const;	// stage sg's partial sums of all-reduce j of step i
	Recipe recipe(const Lane &l, int32_t i) const;	// of step i of the lane's request on its shard (Graph::recipe)
	const std::vector<char> *snapshot_held(const Lane &l, int32_t q, int32_t c) const;	// of any node's, stored or packed
	std::vector<const std::pair<const Name, Values::Held> *> snapshots_held(const Lane &l, int32_t q) const;
	void put(Lane &l, const Name &n, std::vector<char> &&bytes);
	std::vector<int32_t> step_tokens(const Lane &l, int32_t i) const;
	bool rows_tokens(const Lane &l, int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const;
	void retain(Lane &l);
	bool stores(const Lane &l, int32_t q, int32_t step) const;	// its storage, the request's checkpoint of shard q
	// the KV cache it is to take: a step's, or its shard's as a node of it has it now (current); none: it goes on by computing
	struct KvCacheChoice {
		int32_t step = NONE;
		bool current = false;
		explicit operator bool() const { return current || step != NONE; }
	};
	KvCacheChoice kv_cache_to_take(const Lane &l) const;
	bool take_kv_cache(Lane &l);
	bool save(Lane &l);
	const std::pair<const Name, Values::Held> *packed_held(const Lane &l) const;	// the snapshot it packed of its KV cache (one at most)
	bool checkpoint_to_store(const Lane &l, int32_t q, int32_t c) const;
	void store_snapshots(Lane &l);
	bool snapshot_needed(const Lane &l, const Name &n, const Values::Held &s) const;

	// ---- node_catch_up.cpp: CatchUp, a node left behind takes its shard's KV cache farther on (Settings::catch_up)
	KvCacheChoice kv_cache_to_catch_up(const Lane &l) const;	// the one it takes to catch up
	bool gives_kv_cache(const Lane &l) const;	// it gives its KV cache as it is to a node of its shard that asks
	const std::pair<const Name, Values::Held> *packed_to_give(const Lane &l) const;	// ... the snapshot it packed of it, still to give
	bool packing_wanted(const Lane &l) const;	// ... or one is to be packed for who asked
	void answer_kv_cache_ask(Lane &l, int32_t from, const Ask &a, const Awaited &wait);

	// ---- node_copies.cpp: a shard's checkpoints kept off it, by the nodes whose storage holds its weights
	// (Settings::checkpoint_copies)
	bool keeps_copies_of(int32_t q) const;	// of shard q's checkpoints
	std::vector<int32_t> copied_steps(const Lane &l) const;	// ... those of these steps
	void want_copies(const Lane &l, std::vector<Want> &out) const;
	bool has_input(const Lane &l, int32_t i, const Recipe &r, StepJob &job) const;	// (r: the step's recipe)
	bool compute_step(Lane &l);
	bool give_sums(Lane &l);

	// ---- node_fetch.cpp: what it lacks, and takes of others
	std::vector<Want> wants(const Lane &l) const;
	std::vector<Want> list_wants(const Lane &l) const;
	std::vector<Wanted::Group> wanted_groups(const Lane &l) const;
	std::vector<Want> group_wants(const Lane &l, const Wanted::Group &g) const;
	bool reads_value(const Wanted::Group &g, const Name &n) const;	// whether n is held, or coming
	bool reads_node(const Wanted::Group &g, int32_t x) const;	// what is heard of node x
	const std::vector<Want> &wants_kept(Lane &l, const std::vector<HeardChanged> &heard);
	void want(const Lane &l, std::vector<Want> &out, const Name &n, int32_t hint = -1) const;
	bool giver_known(const Lane &l, const Name &n) const;
	void want_sum(const Lane &l, std::vector<Want> &out, const Name &sum, const std::vector<Name> &parts) const;
	void want_round(const Lane &l, std::vector<Want> &out, const Round &a) const;
	std::vector<Want> weights_wanted() const;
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
	uint32_t place() const;	// its place among its stage's nodes: whom of several alike it asks
	// what x says of n (e: its entry; l: the lane n's request is in, none for weights): a node by its record (Graph), a
	// requester its request and the tokens it collected
	std::pair<int, int32_t> gives(int32_t x, const Entry &e, const Name &n, const Lane *l) const;
	bool holds(int32_t x, const Entry &e, const Name &n, const Lane *l) const;
	void ask();
	void ask_for(Fetch &f, const std::vector<Want> &ws, const Lane *l, std::map<int32_t, Datagram> &out);
		struct Asking {
			Fetch *fetch;
		std::vector<Asking> asking;		// what was asked for this time, in that order
		std::set<const Asked *> windows;	// the asks said this time by their windows: those do not go again with what waits
	// same: ws is what f was last asked for (Fetch::listed)
	void ask_for(Fetch &f, const std::vector<Want> &ws, bool same, const Lane *l, AsksOut &o);
	void ask_waiting(AsksOut &o);
	void take(const Piece &p);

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

	// ---- node_slices.cpp: all-reduces in slices (Settings::allreduce_slices)
	bool sliced(const Lane &l, int sg, uint8_t j, int32_t i) const;
	std::optional<std::vector<char>> slice_held(const Lane &l, const Name &n) const;	// a slice it holds, or cuts of what it holds
	void want_slices(const Lane &l, std::vector<Want> &out, const Round &a) const;
	bool give_slices(Lane &l, const Round &a);

	// ---- node_subscribe.cpp: asks kept by the node that is to make what is asked (Settings::asks_kept)
	bool makes(int32_t x, const Entry &e, const Name &n, const Lane *l, bool soon = false) const;
	int maker(int32_t x, const Entry &e, const Name &n, const Lane *l) const;
	int32_t maker_to_ask(const Want &w, const std::vector<int32_t> &xs, int32_t last, const Lane *l, int32_t own) const;
	bool maker_known(const Lane &l, const Name &n) const;
	bool will_have(const Lane &l, const Name &n) const;
	void keep_ask(Give &g, const Lane *l, const Name &n, int32_t from, const Awaited &w);
	// held_changed: the names whose being held changed since it last settled
	void give_awaited(Give &g, const std::vector<Name> &held_changed, const Lane *l);

	// ---- node_coordinator.cpp: the coordinator's role, while it holds it
	void poll(int32_t x);
	void coordinate();
	std::vector<Believed> believed(const Lane &l) const;
	std::vector<Guest> near(int32_t x, const std::map<int32_t, std::set<int32_t>> &by_shard) const;
	std::vector<Guest> guests_for(int32_t x) const;
	std::vector<Guest> holders_for(int32_t x) const;
	void decide();			// its decisions, once a poll period: they walk every node's record
	void decide_on(Lane &l);
	void assign();
	const Told *waiting(int32_t x) const;	// requester x's request, if it waits for a lane
	bool admit();
};

}	// namespace protocol
