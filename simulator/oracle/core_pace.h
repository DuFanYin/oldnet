// Times the work of the protocol and the kernel on each node's core while a request should make progress, against what
// the node had to do. All of it counts as the time that the nominal device's core would take, so that a slower device
// is held to the same amount of work. Due, by RecoveryRates:
// - what goes on all the time: its ticks and its gossip; on a shard, the asks that it repeats and those that the nodes
//   of its stage and of the next repeat, each more often while it waits for a value; on the first and the last stage,
//   which have the tokens, those of every requester that waits for one; and for each pull that it takes part in, the
//   ask repeated;
// - the steps that it makes: the answers of its compute side, and for each value the ask, the answer and the pieces,
//   there and at the node that gives it. Not when it replays the step. A row of steady seconds may end in the middle of
//   a step, whose pieces came in it.
// While a node lacks something, the pieces are due by what the nodes have gained instead: every piece that a node had
// asked for and lacked, once; and at the nodes that sent them as many as that takes, with the parities and what is
// lost. So one that came for nothing is due neither where it arrives nor where it was sent from. For each value that a
// log gained and no step of the node's own takes, the ask and the answer are due once at both ends, however often it
// was asked for: the values of other stages, and other shards' partial sums, which nodes keep for a snapshot.
//
// The node counts whose core worked the longest beyond what was due, apart for the seconds in which the request goes on
// and no node lacks or takes in anything, a snapshot either (core_steady), and the others (core_recovery). In both, it
// may take in the ranges that were asked of another node meanwhile, once.
//
// What was due does not tell whether it is too much. So the core that worked for the largest share of the steady
// seconds is held to the share that the protocol may take of one (core_steady_share). It is a limit for steps of one
// token: the pieces that a prompt's steps have beyond theirs are left out.
#pragma once
#include <cstdint>
#include <map>
#include <utility>

#include "common/indexed_vector.h"
#include "simulator/oracle/recovery_facts.h"
#include "simulator/oracle/recovery_part.h"

namespace simulator {

class CorePace {
public:
	CorePace(const RecoveryFacts &facts, MeasuredParts &measured)
		: facts_(facts),
		  measured_(measured)
	{
	}

	void on_kv_cache_step_changed(int node);
	// The second since the last call, for each node that ran all through it. The facts are still those of its
	// start. is_recovering: something was lost. is_waiting: a request waits for it.
	void count_second(bool is_recovering, bool is_waiting);
	void on_run_end();

private:
	// Of a nominal core.
	struct CoreTime {
		double seconds = 0;  // looked at
		double busy_s = 0, due_s = 0;
		double further_pieces_s = 0;  // StepsDue

		double beyond_due_share() const { return (busy_s - due_s) / seconds; }
		double share_of_one_token_steps() const { return (busy_s - further_pieces_s) / seconds; }
	};
	struct StepsDue {
		double without_pieces_s = 0, pieces_s = 0;
		double further_pieces_s = 0;  // of pieces_s, what a step of one token does not have
	};
	struct Counted {  // by a node since its start
		uint64_t power_epoch = 0;
		uint64_t core_charged_ns = 0, range_bytes_taken = 0, pieces_used = 0, bytes_given = 0;
		uint64_t copied_bytes_given = 0;                        // of bytes_given, for no step
		std::map<std::pair<int, int>, uint64_t> values_logged;  // FakeStorage::Counts
	};
	struct CoreUse {
		Counted counted;                                                    // as of the last second
		uint64_t power_epoch_of_steps = 0;                                  // as of the last step made
		uint32_t incarnation = 0;                                           // the same
		std::map<std::pair<uint32_t, int>, int32_t> last_steps_taken = {};  // by request and stage
		StepsDue steps;                                                     // since the last second
		double pieces_under_way_s = 0;  // of the step after them, in a steady second
		double charged_s = 0;           // in the last second
		CoreTime steady;
		CoreTime recovering;
	};
	void forget_steps_if_wiped(int node);
	void add_step(int node, int shard, uint32_t request, int32_t step);
	void add_given(int node, int shard, const RecoveryRates::Step &rates);
	void add_given_to_head(int shard, double given_s);
	Counted count(int node) const;
	// The pieces that the nodes gained in a second, and those that they gave.
	struct Pieces {
		double weights = 0, values = 0, given = 0;
		double copied_given = 0;   // of `given`, for no step
		double copied_values = 0;  // that its logs gained and its own steps do not take
	};
	double count_copied_values(int node, const Counted &before, const Counted &now) const;
	std::map<int, Pieces> take_pieces();  // since the last call, by node that ran all along
	// Of the pieces given, how many were of use where they went. A piece given at the end of one second arrives in
	// the next, so it is looked at over two.
	double useful_share(const std::map<int, Pieces> &pieces);
	// How many times as often as one that waits for nothing the nodes on a shard repeat their asks.
	struct Askers {
		struct OnShard {
			int nodes = 0;
			double times = 0;  // all together
		};
		common::IndexedVector<OnShard> by_shard;
		std::map<int, double> times_by_node = {};
	};
	bool is_waiting_for_values(int node) const;
	Askers find_askers(bool is_waiting) const;
	double asks_due_share(int node, const Askers &askers) const;
	int count_waiting_requesters() const;
	double pieces_under_way_s(int node) const;
	double late_ranges_s() const;
	// Of the cores looked at for long enough, the one with the most of `measure` (no_node: there is none).
	int find_busiest(CoreTime CoreUse::*time, double (CoreTime::*measure)() const) const;
	void add_busiest_core(RecoveryPart part, CoreTime CoreUse::*time);
	void add_largest_steady_share();

	const RecoveryFacts &facts_;
	MeasuredParts &measured_;
	double due_before_ = 0, given_before_ = 0;  // pieces of all nodes, in the last second
	std::map<int, CoreUse> core_uses_;          // by node
};

}  // namespace simulator
