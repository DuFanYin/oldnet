// How fast a recovery goes. Each part of one is measured of the run's facts (ground_truth.h), and set against the time
// it is to take by the same facts: by the resources there are for it, less what goes before it on them and what others
// ask of them at once. The parts:
// - found: a shard is left with no node; a node comes to it from elsewhere. To take: from the last failure on, or since a
//   node last ran again, which may be the one to come and listens as long, a timeout, in which every node comes to take
//   those of the shard as gone, and what one says to come to all twice: where the nodes are, and once more where two went
//   to one shard; and an ask and its answer: the node that goes asks one that stays on its shard first;
// - pulled: a node is on a shard whose weights its storage lacks, and no other's on it has them; it has them. To take:
//   their bytes over what the nodes that hold them can send it then: of each its link up, less the steps' values and all
//   else it sends ahead of weights, and its storage's reads, shared among those that pull so of it and with the load of its
//   own shard, and at the end of each range what was lost on the way asked again; its own link down and its storage's writes
//   at most. (The shard's other nodes pull one more copy each, for which nothing waits: it goes after all else, and takes
//   what time that leaves);
// - loaded: its storage has them; its compute side does. To take: their read, and what it reads meanwhile for those that
//   pull of it;
// - caught up: every shard has a node that computes; each has one as far as the last step made. So too where the request
//   in turn goes on and a shard's nodes are all behind it by more than the step under way, whatever left them so (none
//   kept a KV cache: they replay their logs, or the stage has none and makes its steps again). To take: a step's time for
//   each step the furthest behind lacks, or its storage's to write what the step puts in its log, whichever is longer (a
//   step waits for the logs of those before it: protocol/serving/log.h), and one more for each stage after the first;
//   and while storages take in what they lack, a log's write waits for the piece of it under way, read or written, and
//   steps_unwritten_most steps go on a piece (copying_s);
// - stepped: then; the last stage has made a step more. To take: a step through every stage, and the head; and where some
//   caught up, the writes of the logs they have not written yet (steps_unwritten_most), which it waits for; and with no
//   ask left with a node, an allowance of half a round of asking at each stage (Rates::round_s): a shard that caught up
//   has but the one node as far as the last step, and the next stage's ask is with it one turn in a round. (An
//   allowance, not the wait itself: it is given at every stage, caught up or not; where a stage has several shards as
//   many nodes hold what it hands on, and the turn comes sooner; the asks for the parts of a stage's own all-reduces,
//   of the nodes of one shard, are not counted. The steps after, walked, have none.)
// - walked: the steps after that, a token each, until something is lost again or the request ends. To take: each a step
//   through every stage, and the head; or, while storages take in what they lack, a piece as above: one a step where
//   they are all those that have a stage's tables, whose rows a step's token names. (So a link down or a storage that
//   lets what no step waits for go first is seen: the copies made after a recovery are pulled while the steps go on.)
// - refilled: a node's storage lacks shards or tables the layout has it hold (it was emptied); it holds them all again. To take:
//   their bytes over what the nodes that hold them can send it then, as many of them as its link down takes
//   (Link::givers_at_once): of each its link up, less all it sends ahead of weights, and its storage's reads, once no
//   first copy is pulled of it (these copies go after all else), shared among those that refill so of it; its own link
//   down and its storage's writes at most (formulas/link.py, refilled; its own shard's read, which takes the storage
//   meanwhile, is no part of it where the links are slower). None of the time it catches a request up: its log's values go first, and these copies
//   begin no new range meanwhile (protocol/exchange/wants.h, WeightsWanted::pressed);
// And of each node's core, the part its protocol's and its kernel's work takes, of the node it takes the most of: while a
// request goes on with nothing lost (core-walk), and while something is, or its own storage lacks what the layout has it
// hold and takes that in (core-recovery).
// What took more than so many times what it was to is slow: the run has not passed (slow). A part is not measured while
// the nodes that run do not all reach each other or cannot compute a request, nor of a node that is stopped or fails
// in it, nor where a node started again fills the shard it had left: then no more is to be asked of it.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "simulator/oracle/ground_truth.h"

namespace simulator {

// What the parts go by, of the run's facts (rates_of, simulator/run/build.h)
struct Rates {
	// a step's time, by stage: its compute, by kind of device (device::Devices::kinds); its waits; the slowest
	// storage's to write its log; and a link up's to give what a node of it gives in it, each of its values once. And
	// besides the stages, the head's rows, by kind, and the ask that the head's step waits for
	struct Step {
		struct Stage {
			std::vector<double> compute_s;
			double wait_s = 0, log_s = 0, up_s = 0;
		};
		std::vector<Stage> stages;
		std::vector<double> head_s;
		double ask_s = 0;
		// The kind of device each stage computes a step as fast as, where its shards' nodes are of these (by shard): a
		// shard's values are there as the first of its nodes makes them, and the stage waits for the last of its shards
		// (one no node is on: none; a stage with none: the nominal)
		std::vector<int> paced_by(const std::vector<std::set<int>> &kinds) const;
		// How long a step takes where the stages compute as fast as these kinds (by stage): through every one of them and the
		// head, whose rows the slowest of them all computes too
		double through_s(const std::vector<int> &paced) const;
		// ... caught up, on the stage that takes the longest, with what it writes in its log; which that is
		size_t slowest(const std::vector<int> &paced) const;
		double caught_up_s(size_t g, const std::vector<int> &paced) const { return std::max(stages[g].compute_s[(size_t)paced[g]] + stages[g].wait_s, stages[g].log_s); }
		double log_most_s() const, up_most_s() const;	// of any stage
	};
	double timeout_s = 0, told_s = 0;	// (told: what one node says has come to all)
	double shard_bytes = 0, range_bytes = 0;	// a shard's weights, and a range of them, as sent: each piece with its heads, and those lost again
	double table_bytes = 0;			// ... a stage's tables, as sent
	double range_again_s = 0;		// ... at a range's end, the rounds of asking again until its last piece has come
	double up = 0, down = 0;		// a link's bytes a second
	struct Storage {
		double rate = 0;		// its bytes a second, read or written (0: no limit)
		double load_s = 0;		// a shard's read (0: no time)
	};
	std::vector<Storage> storages;		// by kind of device (device::Devices::kinds)
	double answer_s = 0;			// from an ask to the first of what it asks for
	double piece_s = 0;			// the longest piece of a storage's read or write, on the slowest, which a log's write waits for (0: no time)
	Step token, chunk;			// a step of a token, and of a prompt's chunk
	// With no ask left with a node (Settings::asks_kept off), a stage's output is asked of one candidate after another, the
	// stage's nodes and the next's: what the round of them takes. A value one node alone holds is had half a round late.
	// (The last stage's, for the head, has that stage's nodes alone, and a token the requester besides: a little less
	// and a little more than this.)
	double round_s = 0;
	int stages = 1;
};

enum class Part { found, pulled, loaded, caught_up, stepped, walked, refilled, core_walk, core_recovery };
constexpr int parts = 9;
const char *name_of(Part p);

struct Pace {
	Pace(const GroundTruth &truth, const Rates &rates) : truth(truth), sim(truth.sim), rates(rates) {}

	void after(int n, bool made);	// after an input of node n's process (made: a KV cache of its came to be after another step)
	// once a second: the nodes to be counted on, whether they can compute a request, and the requests to go on
	void second(const std::vector<int> &world, bool feasible, const std::set<uint32_t> &requests);
	void sent(int from, size_t bytes);	// what a node sent that goes before weights, or with them: all but weights and tables

	struct Took {
		Part part;
		int node = -1, shard = -1;	// the node that came, pulled, loaded, or was the last to catch up or made the step
		uint32_t request = 0;		// (0: of none)
		double at_s = 0, took_s = 0, due_s = 0;	// when it was over (as of the run's start), how long it took, how long it was to
		double times() const { return took_s / due_s; }
	};
	std::vector<Took> took;
	// The most times what it is to take that a part may take, over which the run has not passed. Set over what the small
	// runs (tests/sim_small.sh) come to where nothing is wrong, the most of each said beside:
	// - found, 0.8, with a node a shard;
	// - pulled, 1.9;
	// - loaded, 1.9: a node sent elsewhere as it loads its own shard: that read goes on, and the new one waits for it;
	// - caught-up, 1.1; stepped, 1.6; walked, 1.3;
	// - refilled, 2.4: a stage's nodes emptied together, which take its tables in of the few that hold them;
	// - the cores', 0.11 and 0.47: weights given at the link up's full rate take 0.11 of the compute node's core, and
	//   taken at the link down's, 0.38; a node that computes its steps meanwhile has their part of the core as well, no
	//   more than while nothing is lost.
	static constexpr std::array<double, parts> most{ 1.25, 3.5, 2.1, 2.5, 2, 2, 2.75, 0.15, 0.53 };
	std::vector<std::string> slow() const;		// each part that took more, one under way still included
	void end();					// the run is over: the walks under way and the cores' parts are counted

private:
	const GroundTruth &truth;
	const SimulatedCluster &sim;
	const Rates rates;

	enum class Doing { nothing, pulls, loads };
	struct At {		// a node, as last looked at
		uint64_t life = 0, since = 0;
		int shard = -1;
		Doing doing = Doing::nothing;
		bool gone = false;	// it failed or was stopped since
		double lent_s = 0;	// as it loads: its storage's time for those that pull of it
	};
	std::map<int, At> at;
	void look(int n);

	struct Gap {		// a shard with no node
		uint64_t since = 0, until = 0;	// ... since then; one is to have come by then
	};
	std::map<int, Gap> gaps;	// by shard
	std::set<int> up;		// the nodes that ran, as of the last second
	void left(int shard, uint64_t t);
	uint64_t to_come(uint64_t failed) const;

	// A pull, beside what it was to be: its bytes come as fast as they can, those of the others pulling too, so that none
	// waits for another that was to be done
	struct Pull {
		int node = -1, shard = -1;
		double left = 0, took_s = 0, due_s = 0;	// the bytes to come still; the time a node could give them; ... until none was left
		bool first = false;	// it is the shard's first copy, as last counted: the time goes on while it is
		bool timed = true;	// ... and is said: none that was under way while nothing was to be asked (it takes its part of the storages still)
	};
	std::vector<Pull> pulls;
	struct Refill {		// a storage that lacks shards of the layout's, since then, of a life of its node's: as a pull
		uint64_t life = 0, since = 0;
		double bytes = 0, left = 0, due_s = 0;	// the bytes it lacked; to come still; the time they could come in
	};
	std::map<int, Refill> refills;	// by node
	void refill_looked(int n);
	bool refills_of(int h, int n) const;	// h's storage has a shard or tables n's lacks
	double due(const Refill &r) const;
	std::map<int, double> ahead;	// by node: the bytes it sent ahead of weights that its link up has yet to carry
	uint64_t carried = 0;		// up to when the pulls are counted
	void carry();
	bool gives(int h, const Pull &p) const;
	bool first(const Pull &p) const;
	double due(const Pull &p) const;

	struct Again {		// a request after a shard had no node that computes
		enum class Doing { waits, catches_up, steps } doing = Doing::waits;
		uint64_t since = 0;
		int32_t to = protocol::EMPTY;
		double due_s = 0;
	};
	std::map<uint32_t, Again> again;	// by request
	struct Walk {		// ... with nothing lost: the token steps made in a row, from the first's end on
		uint64_t since = 0, at = 0;
		int32_t from = protocol::NONE, to = protocol::NONE;
		double due_s = 0;
	};
	std::map<uint32_t, Walk> walks;
	void walk(uint32_t request, int32_t made);
	void walked(uint32_t request);		// the walk is over
	struct Core {		// a node's core, while a request goes on: the time (s) and what its protocol and kernel took of it
		uint64_t life = 0, charged = 0;
		double s[2] = {}, took_s[2] = {};	// with nothing lost, with something
	};
	std::map<int, Core> cores;
	std::set<uint32_t> going;		// the requests to go on, as of the last second
	std::vector<int> world;			// the nodes to be counted on, as of then (none: nothing is measured)
	bool computed = false;			// every shard had a node that computes, as last looked at
	void compute_looked();
	bool behind(uint32_t request) const;	// a shard's farthest node is behind the request by more than the step under way
	void goes_on(uint32_t request);		// the request in turn goes on: it catches up, if it is behind
	void catch_up(uint32_t request, Again &a);
	void steps_on(uint32_t request, Again &a);
	std::vector<int32_t> farthest(uint32_t request) const;	// by shard: the step its farthest node's KV cache is after
	void on(int n, uint32_t request, Again &a);
	bool chunk(uint32_t request, int32_t i) const;		// step i is of several tokens, a prompt's
	std::vector<int> paced() const;			// by stage: the kind of device it computes as fast as now (Rates::Step::paced_by)
	double step_s(uint32_t request, int32_t i, bool through) const;
	double copying_s(bool rows, double log_s) const;	// a step's wait for the storages that take in what they lack, or give it
	std::vector<double> times_given() const;	// by stage
	void add(Part p, int node, int shard, uint32_t request, double took_s, double due_s);
	const Rates::Storage &storage(int n) const { return rates.storages.at((size_t)sim.env.devices.kind(n)); }
	double now_s() const { return sim.env.queue.now / 1e9; }
	static std::string said(const Took &t);
};

}	// namespace simulator
