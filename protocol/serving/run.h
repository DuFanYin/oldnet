// A request's run on a node, in a lane: the values it holds, its KV cache and the step computed from it (the request
// itself and its tokens are its header's). Nested by lifetime: the lane, the run, the KV cache, the step. When an outer
// one is replaced the inner ones are made anew, whole, not emptied piece by piece.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"
#include "protocol/serving/values.h"
#include "protocol/io/compute.h"
#include "protocol/io/storage.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/log.h"
#include "protocol/serving/residence.h"

namespace protocol {

// ---- a step, and the KV cache it is computed from
struct Step {
	int32_t i = 0;
	Recipe recipe;			// the step's, on its shard: the same for as long as the step lasts
	bool running = true;		// the compute side has it (until its next all-reduce or its end)
	int waiting = -1;		// the all-reduce it waits at (-1: none)
	// Of what it waits for there, in order, how many it held when it last looked (resume_step goes on from there):
	// of the parts (at the head's, of those it gathers first), and of the sum's slices.
	uint32_t held = 0, held_slices = 0;
	void waits_at(int j)
	{
		running = false;
		waiting = j;
		held = held_slices = 0;
	}
	// the all-reduce whose slices it gave the compute side, the sum's slice still to come back (-1: none)
	int slicing = -1;
	// at the head's all-reduce: its own argmax, which goes before the gathered ones in its part
	std::vector<char> head_own;
};
// The request's KV cache on this node: one at a time, for the node's shard, built from the empty one on. When it is
// dropped (Lane::drop_kv_cache) another KvCache is made in its place, whole: none held, no step, nothing asked of the
// compute side or the storage for it, and a version of its own, which the compute side's answers carry.
struct KvCache {
	explicit KvCache(uint32_t version = 0) : version(version) {}	// of this version, none held
	uint32_t version;
	int32_t cache = NONE;		// the last step it includes (NONE: none held; EMPTY: the empty one)
	std::optional<Step> step;
	// Since when the compute side has no step of it running: none begun, or the step waits at an all-reduce (0: one
	// is running). What the step is stopped for holds the node up from then.
	uint64_t stopped_at = 0;
	// key: `cache`. What its next steps take was read from its logs for that cache (read_log)
	OnChange<int32_t> log_read{ NONE };
	// the step held back for its storage though it has all it takes (NONE: none; compute_step)
	int32_t held_back = NONE;
};

// ---- a request's run: from when the lane is given it until the lane is given another, or none. The request itself and
// its tokens are its header's (Lane::head)
struct Run {
	RunId id;
	Values values;			// the steps' values it holds whole, and what it made for who asked
	// The key under which the step values were last scanned for those to drop (retain).
	struct Retained {
		int32_t shard, cache;
		uint64_t values;	// Values::count
		uint64_t asked;		// Jobs::changes
		bool operator==(const Retained &) const = default;
	};
	OnChange<Retained> retained;
	KvCache kv;
	// changes: the node's change list, where its values note what comes to be held or is dropped
	Run(const RunId &id, uint32_t version, Changes &changes) : id(id), values(&changes.held), kv(version) {}

private:
	friend class Lane;	// alone reads and writes what follows
	// Cached of the request's logs: for this stage, a step before which they hold, written, all that each step takes
	// alike on every shard of the stage. It only moves forward, as a log only grows; for another stage than the one
	// the node is on it says nothing. Lane::note_filled writes it; Lane::filled_from goes on from it.
	struct Filled {
		int stage = -1;
		int32_t from = 0;
	} filled;
	// The recipes Lane::recipe computed, of the steps it asks for next and of those it fills its log with: what each
	// is follows from the key and the step alone, so whether one is kept changes no answer, and Lane::recipe, a
	// question, writes them (mutable). Key: the shard it is on, what is loaded there and what its storage holds;
	// when the key changes they are computed again. A step takes its own recipe as it begins.
	struct RecipesBy {
		int32_t shard;
		uint32_t epoch;		// Residence::epoch
		uint64_t stored;	// Residence::stored_changes
		bool operator==(const RecipesBy &) const = default;
	};
	mutable OnChange<RecipesBy> recipes_by;
	mutable std::map<int32_t, Recipe> recipes;	// by step
};

// ---- the lane: where a node computes a request, one at a time
// It knows nothing of datagrams, of the node's uplink, of whom a value is asked or who asks it for one: what it lacks
// is said by name (needs), and what arrives is put. Of its node it reads where the node serves, writes its logs and its
// header, and calls the compute side and the storage: all bound at construction.
class Lane {
public:
	Lane(const Env &env, const Verifier &verify, const Residence &res, ComputeSide &cmp, NodeStorage &store, Logs &logs, Headers &headers, Changes &changes)
		: env_(env), verify_(verify), res_(res), cmp_(cmp), store_(store), logs_(logs), headers_(headers), changes_(changes)
	{
	}
	const RequestId &request() const { return request_; }		// the one it computes (none: it computes none)
	const Run *run() const { return run_ ? &*run_ : nullptr; }	// its run (nullptr: none)
	const LaneRecord &record() const { return record_; }		// what it says of the lane, as of the node's last settle
	void keep_record() { record_ = record_now(); }			// (the node settles)
	uint64_t steps_held_back() const { return steps_held_back_; }	// how many steps' start was held back for its storage (compute_step)
	const Env &env() const { return env_; }
	const Residence &res() const { return res_; }
	const Logs &logs() const { return logs_; }

	// Every method below requires a run, except tell, held and round_bytes.
	//
	// tell: the request to compute from now on, or none; the lane is not told why. If it is another than the one it
	// computes, the run it has is destroyed whole and a new one made: the only place a run begins and ends. Returns
	// whether one did.
	bool tell(const std::optional<RequestId> &r);
	// the request itself and its tokens, as its header has them in memory (nullptr: the request itself is not here
	// yet)
	const Headers::Held *head() const { return run_ ? headers_.held(run_->id.request) : nullptr; }
	// Does its next action; requires a run whose request is here, on a shard with its weights loaded. rows_lacked:
	// set to the step's rows when the step must take them and does not hold them.
	bool next(std::optional<Name> &rows_lacked);
	// Replay (spec: Replay): a step whose values the node's logs hold takes them from its own storage, and asks no
	// one. of_log: n is a value one of its next steps takes from others (the step's input, its rows, the sum of an
	// all-reduce) and a log of the request in its storage holds it, the log of its stage or of a stage it served
	// before. The next steps are those up to steps_asked_ahead past its KV cache, as far as it asks others ahead.
	// read_log reads such values into memory (returns whether it asked the storage for any); holds counts them, so
	// they are not asked of another node.
	bool of_log(const Name &n) const;
	// A value was read of a log in its storage, for a step of its own or for another node: if its next steps take it
	// of its log (of_log) and it is not in its memory, it is put as a value that came from another node.
	void read_from_log(const Name &n, const std::vector<char> &bytes);
	// whether its next step waits for the storage alone (compute_step)
	bool held_back() const { return run_ && run_->kv.cache != NONE && !run_->kv.step && run_->kv.held_back == run_->kv.cache + 1; }
	bool read_log();
	// How many steps its storage has still to write that the lane waits for: the steps with a value put to a log
	// and not written, counted once per log. In its request's log for the stage it is on, only those before step
	// `before` (later ones are filled ahead, or are the step's own, taken before it begins). In its request's logs
	// for the stages it left, and in the logs of a request the lane no longer has, every one.
	int steps_unwritten(int32_t before) const;
	// Filling the log (spec: FillLog). Where its stage's log does not hold what a step takes, for steps through
	// `through` (below 0: none), the log is filled: what every node of the stage takes alike and logs (log_takes)
	// is taken from whoever has it, so that the step is replayed and not made from what each all-reduce is asked
	// for in its turn. This happens at any time on a shard with the request: its weights loaded or not, with a KV
	// cache or none, whatever its own steps wait for. Its own part of the handoff and its stage's output are not
	// taken: the replay makes them. The caller says through which step: the lane knows of no other node's log.
	//
	// fill: the names its log lacks now. It takes `cells` steps from the first not written whole (filled_from),
	// less those that wait for its storage; skips the steps its own next steps ask for (needs); goes no further
	// than `through`; and returns the values of those steps that no log of its holds. A value filled and not yet
	// written keeps its step among the cells, and so does a step its other logs have not written yet (the previous
	// request's, a stage's it left). So what is being taken and what waits for the storage together never exceed
	// those cells: while the storage is busy (loading its weights) nothing more is taken.
	std::vector<Name> fill(int32_t through, int cells) const;
	// Call as the node settles, with the same `through`: where fill goes on from (Run::filled) moves past what the
	// storage has written since. fill gives the same without it, only looking at those steps again.
	void note_filled(int32_t through);
	void drop_kv_cache();
	// Drops from memory the step values that no step to come takes or makes (memory_goes). heads_asked: the steps
	// whose head's part it is to make for an asker (Jobs::heads_asked): the last stage's output of such a step is
	// what the part is made from, and stays until the part is made. jobs_changed: Jobs::changes.
	void retain(const std::vector<int32_t> &heads_asked, uint64_t jobs_changed);
	// Whether the copy in its memory of value n, held as h, goes. Memory holds what the lane's next steps take and
	// make (Graph::kept), and what a value being made for an asker is made from; the rest is its logs' (what the
	// storage has not written of them yet stays in memory with the storage: NodeStorage::log_put).
	bool memory_goes(const std::vector<int32_t> &heads_asked, const Name &n, const Values::Held &h) const;
	// Call as the node settles: records since when no step of its KV cache runs (KvCache::stopped_at).
	void note_stopped(uint64_t now);
	std::string waits() const;	// one line: its request, its KV cache and the step it computes
	// What it made or read for an asker is a value in its memory while it is asked for, which Jobs says: put_made
	// puts it; drop_made drops those of these names (ascending) that are held for that alone.
	void put_made(const Name &n, std::vector<char> &&bytes);
	void drop_made(const std::vector<Name> &names);
	// its values
	const std::vector<char> *held(const Name &n) const;	// a step value in its memory (nullptr: not held)
	// Whether it has n whole without asking another node: in its memory, or where it reads it itself (its log; the
	// request itself and a token, which its header has).
	bool holds(const Name &n) const { return held(n) != nullptr || of_log(n) || headers_.holds(n); }
	bool has(const Name &n) const;	// as held, and for the request itself or a token: its header has it in memory
	void put(const Name &n, std::vector<char> &&bytes);
	// How far its stage's log is put, for every step's values as its recipes have them: LaneRecord::log_to. Calling
	// it moves the log's cached reach forward (Log::to); the lane's own state stays as it was.
	LogTo log_to() const;
	// the bytes of a part of stage sg's all-reduce j at step i
	AllreduceBytes round_bytes(int sg, uint8_t j, int32_t i) const;
	const Recipe &recipe(int32_t i) const;	// of step i of the lane's request on its shard, cached (Run::recipes)
	std::vector<int32_t> step_tokens(int32_t i) const;
	bool rows_tokens(int g, int32_t i, std::vector<int32_t> &out, std::vector<int32_t> *missing) const;
	// The compute side's answers. Each must be of the lane's run as it still is (the caller judges that by what
	// they were asked in): of the step it computes, or of its KV cache.
	void partial_out(int32_t step, uint32_t allreduce, std::vector<char> &&partial);
	void sum_out(int32_t step, uint32_t allreduce, std::vector<char> &&sum);
	void hidden_out(int32_t step, std::vector<char> &&hidden);
	void done(int32_t step, StepResult &&result);
	// all-reduces in slices (Round::sliced)
	// a slice it holds, or cut from the whole it holds
	std::optional<std::vector<char>> slice_held(const Name &n) const;

	bool on_shard() const { return res_.shard() >= 0; }
	int stage() const { return env_.layout.stage(res_.shard()); }

private:
	const Env &env_;
	const Verifier &verify_;
	const Residence &res_;	// its shard, and what the compute side has loaded
	ComputeSide &cmp_;
	NodeStorage &store_;
	Logs &logs_;
	Headers &headers_;	// the requests' own: the request itself and its tokens
	Changes &changes_;	// the node's change list: the run notes what it comes to hold, drops and puts
	uint32_t run_counter_ = 0, version_counter_ = 0;	// ids that tell its runs and their KV caches apart
	uint64_t steps_held_back_ = 0;
	RequestId request_;
	std::optional<Run> run_;	// tell alone creates and destroys it
	LaneRecord record_;

	LaneRecord record_now() const;
	// what a step takes that every node of the stage takes alike and logs: its input and the sums, of its recipe r
	std::vector<Name> log_takes(const Recipe &r) const;
	// the first step for which the request's logs do not hold, written, all that it takes alike (log_takes)
	int32_t filled_from() const;
	bool fills(int32_t through) const;	// `through` is past the steps its own next steps ask for (needs)
	int32_t asked_to() const;		// ... the last of those (EMPTY: none, while it computes none)
	// what read_log should read now: values of its logs neither held nor being read
	std::vector<Name> log_reads() const;
	bool has_input(int32_t i, const Recipe &r, StepJob &job) const;	// r: the step's recipe
	void log(const Name &n);	// a step's value it came to hold, into its stage's log
	bool compute_step(std::optional<Name> &rows_lacked);
	bool resume_step();
	bool resume_sliced(const Round &a);
};

// ---- memory budget of the runs (Node::held_most)
// The most bytes of requests' values on a node of a stage of P shards, in three parts: per layer of the stage, for the
// PLE layer's own all-reduce, and the rest. kept: values held whole (of the steps its next steps take and make, of
// those its storage has not written yet, of those it fills its log with). flight: the step it computes, with what
// arrives for it in pieces. A step has at most `tokens` tokens (a prompt's chunk).
struct RequestValues {
	uint64_t kept_layer = 0, kept_ple = 0, kept = 0, flight_layer = 0, flight_ple = 0, flight = 0;
	uint64_t of_stage(uint64_t layers, bool ple) const
	{
		return layers * (kept_layer + flight_layer) + (ple ? kept_ple + flight_ple : 0) + kept + flight;
	}
};
// The values of one whole step, as its log has it (kept_layer, kept_ple, kept).
RequestValues step_values(const Layout &layout, int tokens, const ValueBytes &b);
// The most steps whose values a node holds whole: those its KV cache passes next, the one it computes and those it asks
// others ahead for (Graph::kept); those it computed that its storage has not written yet (steps_unwritten_most); and
// those it fills its log with while they wait for the storage, less what its other logs have waiting (Lane::fill): the
// lane's next request, or a node moved to another stage, finds the previous one's still waiting there.
inline int steps_held_most(const Link &l) { return steps_asked_ahead + steps_unwritten_most + l.givers_at_once(); }
RequestValues request_values_most(const Layout &layout, const Terms &t, int tokens, const ValueBytes &b);

}	// namespace protocol
