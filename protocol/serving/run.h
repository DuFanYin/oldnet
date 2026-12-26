// A request's run on a node, in a lane: the values it holds, its KV cache and the step computed from it; the request
// itself and its tokens are its header's (protocol/serving/headers.h). Nested by how long each lives: the lane, told of
// one request at a time; the run, from when the lane is told of the request's admission until every token of it is in the
// node's storage, or it is told the request is done, or of its next; the KV cache; the step. When an outer one changes
// the inner is made anew, whole, not emptied piece by piece.
//
// It knows nothing of datagrams, of the node's link up, of whom a value is asked or who asks one of it, nor of what the
// coordinator's role is: what it lacks it says by name (Need), and what comes is put. Of its node it reads where the
// node serves and calls the compute side and the storage (Host); what else is the node's it is given each time, as
// data (Outside).
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"
#include "protocol/exchange/owner.h"
#include "protocol/exchange/values.h"
#include "protocol/io/compute.h"
#include "protocol/io/network.h"
#include "protocol/io/storage.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/log.h"
#include "protocol/serving/residence.h"

namespace protocol {

// The node a lane is on, as the lane reads it and calls it. The node's own, none of
// it the lane's: the group's layout and terms, the value graph, where the node serves, its compute side and its storage
// with the requests' logs there, and the counts its runs and their KV caches are told apart by
struct Host {
	const int id;
	const Layout &layout;
	const Terms &terms;	// the group's
	const Switches &switches;
	const Timing &times;
	const bool verify;
	const Graph &graph;
	const Residence &res;	// its shard, and what the compute side has loaded
	ComputeSide &cmp;
	NodeStorage &store;
	NodeNetwork &net;	// (its log)
	uint32_t &run_counter, &version_counter;
	uint64_t &steps_held_back;	// Node::Counts::steps_held_back
	Logs &logs;
	Headers &headers;	// the requests' own: the request itself and its tokens
};

// What a lane is given of its node each time it is called, besides: what is neither the lane's own nor where the node
// serves. Read then, none of it kept
struct Outside {
	uint64_t now = 0;
	// the node holds the coordinator's role: it serves no shard, whatever shard it is on
	bool role = false;
	// What others ask of the lane's run and it does not hold: the steps whose head's part it is to make for one that asked (what the last stage hands on of such a step is
	// what the part is made of: held until the part is made, Lane::memory_goes); asked_changed: counts the changes of
	// what it is to make (Give::jobs_changed)
	std::vector<int32_t> heads_asked;
	uint64_t asked_changed = 0;
	// through which step the log of its stage is put, of what its nodes log alike, by the node of it that says the most
	// (RunExchange::log_heard; NONE: none says): its own is filled as far (Lane::fill)
	int32_t log_heard = NONE;
};

// ---- a step, and the KV cache it is computed from
struct Step {
	int32_t i = 0;
	Recipe recipe;			// of the step on its shard: the same as long as the step is
	bool running = true;		// the compute side has it (until its next all-reduce or its end)
	int waiting = -1;		// the all-reduce it waits at (-1: none)
	// ... and of what it waits for there, in order, how many it held when it last looked (Lane::resume_step): of the parts
	// (at the head's, of those it gathers first); of the sum's slices
	uint32_t held = 0, held_slices = 0;
	void waits_at(int j)
	{
		running = false;
		waiting = j;
		held = held_slices = 0;
	}
	int round = -1;			// the last all-reduce whose part it made (-1: none yet)
	bool handed = false;		// what its stage hands on of the step is made
	int slicing = -1;		// the all-reduce whose slice it gave the compute side, the sum's slice to come back
	std::vector<char> head_own;	// at the head's all-reduce: its own best, before the gathered ones
};
// The request's KV cache on this node: one at a time, of the node's shard, from the empty one on (Lane::next). When it is
// let go of (drop_kv_cache) another is made in its place, whole: none held, no step, nothing asked of the compute side or
// the storage for it, and a version of its own, which the compute side's answers carry
struct KvCache {
	explicit KvCache(uint32_t version = 0) : version(version) {}	// of this version, none held
	uint32_t version;
	int32_t cache = NONE;		// the step it is after (NONE: none held)
	std::optional<Step> step;
	// since when the compute side has no step of it: none begun, or the step waits at an all-reduce (0: it has
	// one). What the step is stopped for holds the node up from then (settle)
	uint64_t stopped_at = 0;
	int32_t log_read = NONE;	// the step it was after when what its next steps take was last read of its logs (read_log)
	int32_t held_back = NONE;	// the step its storage holds back, all it takes there (NONE: none; compute_step)
};

// ---- a request's run: from when it is told of its admission until every token of it is in the node's storage, or it is
// told the request is done, or of the lane's next. The request itself and its tokens are its header's (Lane::head)
struct Run {
	RunId id;
	Values values{ true };		// the steps' values it holds whole, and what it made for who asked
	// what came to be held or was let go of since it last settled, the request itself and its tokens among them, taken as
	// it settles
	std::vector<Name> held_changed;
	// the step's values put (Lane::put), each time one was, until who takes the values of others has seen them: what
	// was made with one and is lacked still is late from then (Sources::expect_made_with)
	std::vector<Name> step_values_put;
	// what the step's values were last gone through by, for those kept no more (retain)
	struct Retained {
		int32_t shard, cache;
		uint64_t values;	// Values::count
		uint64_t asked;		// Outside::asked_changed
		bool operator==(const Retained &) const = default;
	};
	std::optional<Retained> retained;
	// Filling its log (Lane::fill): of the stage it is on, the first step of which its log does not hold, written,
	// all that a step takes alike on every shard of the stage. Its logs' own, kept here: only moved on, as a log only
	// grows; of another stage than the one it is on, it is from the first step again
	struct Filled {
		int stage = -1;
		int32_t from = 0;
	} filled;
	// The recipes of the steps it asks for next and of those it fills its log with (Lane::recipe), each worked out once
	// of the shard it is on, what is loaded there and what its storage holds: as one of these is other, again. A step
	// takes its own as it begins
	struct Recipes {
		int32_t shard = -1;
		uint32_t epoch = 0;	// Residence::epoch
		uint64_t stored = 0;	// Residence::stored_changes
		std::map<int32_t, Recipe> of;	// by step
	};
	mutable Recipes recipes;
	KvCache kv;
	Run(const RunId &id, uint32_t version) : id(id), kv(version) {}
};

// ---- the lane: where a node computes a request, one at a time
struct Lane {
	explicit Lane(const Host &host) : host(host) {}
	const Host &host;
	Told told;			// joined, and written by the coordinator's decisions
	std::optional<Run> run;		// while told is live: tell alone makes it and lets it go
	LaneRecord rec;			// what it says of it, as of its last settle: of told's admission

	// What the lane is told, and what its run does (each but tell, record, held and round_bytes: of a lane with a run).
	// What it is told is joined, and that its request ended, as its header knows it: what is of an admission before, or of
	// a request done, goes whole (its run), and a request in it has a run, until every token of it is written. The one
	// place where a run begins and ends; whether one did
	bool tell(const Told &t);
	// the request itself and its tokens, as its header has them in memory (none: the request itself is not here yet)
	const Headers::Held *head() const { return run ? host.headers.held(run->id.request) : nullptr; }
	// its next action (of a run with its request); rows_lacked: see compute_step
	bool next(std::optional<Name> &rows_lacked);
	// Replay: a step whose values the node's logs hold takes them of its own storage, and asks no one. of_log: a value
	// one of its next steps takes of others (what the step begins with, its rows, the sum of an all-reduce) that a log
	// of the request in its storage holds, of its stage or of one it served before; the next steps: those
	// steps_asked_ahead after its KV cache, as far as it asks others ahead. Such a value is read into memory
	// (read_log; whether it asked for any) and is not asked of another (RunExchange::holds)
	bool of_log(const Name &n) const;
	bool read_log();
	// What its storage has still to write, that the lane waits for: the steps of which a value is put to a log and not
	// written, a log's step each. Of its request's log of the stage it is on, those before step `before` (those from it
	// on are filled ahead, or are the step's own, taken before it begins); of its request's logs of the stages it left,
	// and of a request the lane has no more, every one
	int steps_unwritten(int32_t before) const;
	// FillLog: a node of its stage says its log is put further than this one's holds what a step takes. Of the steps
	// through that one, what every node of the stage takes alike and logs (log_takes) is asked of the stage's nodes,
	// so that the step is replayed and not made of what each all-reduce is asked for in its turn: at any time, on a
	// shard with the request, its weights loaded or not, with a KV cache or none, whatever its own steps wait for. Its
	// own part of the handoff and what its stage hands on are not asked: the replay makes them.
	// fill: the names to ask now. Of the cells from the first not written whole (Run::Filled), as many as the link
	// down takes links up at once (Link::givers_at_once), those past the steps its own next steps ask for (needs), no
	// further than the stage's nodes say: the values no log of its holds. A value filled and not yet written holds its
	// cell among them, and so does a step its other logs have not written yet (the last request's, the stage's it left),
	// so what is asked and what waits for the storage are no more than those cells' together: while the storage is taken
	// (its weights being loaded) nothing more is asked. The nodes its shard's weights are asked of take a cell's
	// place each (Residence::its_shards_places): they and the log come by the one link down, and the log can wait, for a
	// step is filled and replayed sooner than it was made. fill_on moves the first cell on
	std::vector<Name> log_takes(const Recipe &r) const;
	std::vector<Name> fill(const Outside &o) const;
	void fill_on(const Outside &o);
	void drop_kv_cache();
	void retain(const Outside &o);
	// Whether its memory's copy of a value n goes, held as h: memory holds what the lane's next steps take and make
	// (Graph::kept), and what is made of for those that ask while it is made; the rest is its logs' (and what of them the
	// storage has not written yet stays in memory with the storage: NodeStorage::log_put)
	bool memory_goes(const Outside &o, const Name &n, const Values::Held &h) const;
	// as its node settles: since when no step of its runs (KvCache::stopped_at); and the names whose being held
	// changed since the last time, taken (Run::held_changed)
	void note_stopped(uint64_t now);
	const std::vector<Name> &take_held_changed();
	LaneRecord record() const;	// what it says of the lane, as it is now
	std::vector<Need> needs(const Outside &o) const;
	// the step it computes has the sum of each all-reduce of its own stage (the head's apart): the next step's are asked for
	bool summed() const;
	// its values
	const std::vector<char> *held(const Name &n) const;	// a step's value
	bool has(const Name &n) const;	// ... or the request itself or a token
	void put(const Name &n, std::vector<char> &&bytes);
	// how far the log of its stage is put, of every step's values as its recipes have them: LaneRecord::log_to. Asked,
	// the log's reaches are moved on to it (Log::to): the lane's own state is as it was
	LogTo log_to() const;
	AllreduceBytes round_bytes(int sg, uint8_t j, int32_t i) const;	// stage sg's partial sums of all-reduce j of step i
	int32_t filled_from() const { return run->filled.stage == stage() ? run->filled.from : 0; }
	const Recipe &recipe(int32_t i) const;	// of step i of the lane's request on its shard (Graph::recipe), kept (Run::Recipes)
	std::vector<int32_t> step_tokens(int32_t i) const;
	bool rows_tokens(int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const;
	// the compute side's answers, each of the lane's run as it is still (who gives them judges that by what they
	// were asked in): of the step it computes, or of its KV cache
	void partial_out(int32_t step, uint32_t allreduce, std::vector<char> &&partial);
	void sum_out(int32_t step, uint32_t allreduce, std::vector<char> &&sum);
	void hidden_out(int32_t step, std::vector<char> &&hidden);
	void done(int32_t step, StepResult &&result);
	void kv_cache_lost();
	// all-reduces in slices
	bool sliced(int sg, uint8_t j, int32_t i) const;
	std::optional<std::vector<char>> slice_held(const Name &n) const;	// a slice it holds, or cuts of what it holds

	// it serves its shard: on one, and without the coordinator's role
	bool on_shard(const Outside &o) const { return !o.role && host.res.shard >= 0; }
	int stage() const { return host.layout.stage(host.res.shard); }

private:
	std::vector<Name> log_reads() const;	// what read_log is to read now: of its logs, neither held nor being read
	bool has_input(int32_t i, const Recipe &r, StepJob &job) const;	// (r: the step's recipe)
	void log(const Name &n);	// a step's value it came to hold, into its stage's log
	bool compute_step(std::optional<Name> &rows_lacked);
	bool resume_step();
	bool resume_sliced(const Round &a);
};

// ---- what the runs hold at most, as a node's budget counts it (Node::held_most)
// The requests' values on a node of a stage of P shards, most bytes: per layer of the stage, of the
// PLE layer's own all-reduce, and besides; kept (whole: those of the steps its next steps take and make, those its
// storage has not written yet, and those it fills its log with), in flight (the step it computes, with what comes of it
// in pieces); a step of `tokens` tokens at most (a prompt's chunk)
struct RequestValues {
	uint64_t kept_layer = 0, kept_ple = 0, kept = 0, flight_layer = 0, flight_ple = 0, flight = 0;
	uint64_t of_stage(uint64_t layers, bool ple) const
	{
		return layers * (kept_layer + flight_layer) + (ple ? kept_ple + flight_ple : 0) + kept + flight;
	}
};
// ... of one step whole, as its log has it (kept_layer, kept_ple, kept)
RequestValues step_values(const Layout &layout, int tokens, const ValueBytes &b);
// The steps whose values a node holds whole at most: those its KV cache is next to pass, the one it computes
// and those it asks others ahead for (Graph::kept); those it computed and its storage has not written yet
// (steps_unwritten_most); and those it fills its log with, while they wait for the storage, less what its other logs
// have waiting (Lane::fill): the lane's next request, or a node moved to another stage, finds the last one's there still
inline int steps_held_most(const Link &l) { return steps_asked_ahead + steps_unwritten_most + l.givers_at_once(); }
RequestValues request_values_most(const Layout &layout, const Terms &t, int tokens, const ValueBytes &b);

}	// namespace protocol
