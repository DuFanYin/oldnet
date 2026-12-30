// How much of a node's uplink, storage or core one kind of work can have now, beside the others that use it.
//
// One rule orders them all: work goes by what waits for it (protocol::Priority). What a step waits for goes first and
// has a bound for each step, then comes what steps wait for with no such bound, then what a recovery waits for, and
// then what nothing waits for. What is of one priority shares alike: each has its part, and what one does not need the
// others have. What is needed of each follows from which nodes are there, what each has and lacks, and how fast the
// links and storages are, never from what the run spent on it.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <vector>

#include "protocol/base/names.h"
#include "simulator/oracle/ground_truth.h"
#include "simulator/oracle/recovery_facts.h"
#include "simulator/oracle/recovery_rates.h"
#include "simulator/oracle/stage_logs.h"

namespace simulator {

enum class Work : uint8_t {
	step,  // the values of the steps being made, their table rows, and what a replay reads
	log,   // the logged values of a step, to write them or to give them to a node that backfills its log
	copy,  // weights, tables and snapshots, given or taken
	load   // of a node's own weights
};
struct ResourceUse {
	Work work;
	protocol::Priority priority;
	double share;  // of the resource, that it takes if nothing else is there (1: all that it can have)
};
// What each of so many more of this work and priority has of a resource. Those of the same work and priority among the
// uses are the ones asked about, and do not count.
double share_left(std::span<const ResourceUse> uses, Work work, protocol::Priority priority, int askers = 1);

// The weights, the tables and the snapshots that storages take in while a request goes on, and which storages they keep
// busy.
class CopiesUnderWay {
public:
	explicit CopiesUnderWay(const GroundTruth &truth);

	// The node's storage takes in a copy, or has what another one takes in.
	bool use_storage_of(int node) const
	{
		return copying_.contains(node) || is_taking(node) || takers_from(node) > 0 ||
			snapshot_givers_.contains(node);
	}
	bool is_taking(int node) const { return missing_by_taker_.contains(node) || snapshot_takers_.contains(node); }
	int takers_from(int node) const;  // that lack weights or tables that the node's storage has
	// What the node's storage has yet to take in; and its part of what others have, if all that have an object give
	// as much of it. Bytes as they are sent.
	double bytes_to_take(int node, const RecoveryRates &rates) const;
	double bytes_to_give(int node, const RecoveryRates &rates) const;
	// For some stage, every storage with its tables is in use for a copy.
	bool delay_table_rows() const;
	// The least that a step takes beside them (0: there are none). A storage takes one turn after another, and what
	// a step waits for goes before the next turn of a copy. So the write of a log waits for one turn, and
	// steps_per_turn steps go by for each.
	double min_step_s(const RecoveryRates &rates, double log_s, int steps_per_turn) const;

private:
	const SimulatedCluster &cluster_;
	std::map<int, StorageContents> missing_by_taker_;
	void add_snapshots(const GroundTruth &truth);

	// A node lacks a snapshot while another storage has a later one of a shard whose weights the layout has it
	// store than its own is. It has one only when that is whole, and that comes last: after the partial sums and
	// the log that it is installed with. So a node that takes any of these lacks one.
	std::set<int> snapshot_takers_, snapshot_givers_;
	std::set<int> copying_;  // nodes whose storage has a turn to do that no step waits for, still of use or not
};

// Its shard waits for this node's copy of its weights, or did until now: no other node on the shard has them, and none
// with a lower id is there, which would make it the one to pull first.
bool waits_for_copy_of(const GroundTruth &truth, int node);
// Until then the node takes it that others of its shard are there which are gone, and so asks for its shard's weights
// as for a further copy: it has to miss each for a failure timeout, from its own start at the earliest (Liveness).
protocol::Time misses_others_on_shard_at(const RecoveryFacts &facts, int node);

class ResourceShares {
public:
	explicit ResourceShares(const RecoveryFacts &facts);  // as they are now

	// ---- a node that gives
	// Bytes a second to each of so many takers: what its uplink carries and its storage reads.
	double given_bytes_per_s(int node, Work work, protocol::Priority priority, int takers) const;
	// The same of the ranges of weights and tables: a taker asks for only a few at a time, each is read before it
	// is sent, and the node holds only a few for others.
	double range_bytes_per_s(int node, protocol::Priority priority, int takers) const;

	// ---- a node that takes
	// Ranges that it writes at that priority. The max_providers largest offers count.
	struct TakenRanges {
		double bytes_per_s = 0;
		// At the end of an object, while no range is left to ask for: how long the links of those that are done
		// sooner wait for the last one.
		double last_ones_s = 0;
	};
	TakenRanges taken_ranges(
		int node, protocol::Priority priority, std::vector<double> offers, size_t max_providers) const;
	// Logged values, of which it writes each step whole (RecoveryRates' log_s).
	double log_bytes_taken_per_s(double offered_per_s, int takers) const;
	const LackedLog *lacked_log_of(int node) const;  // nullptr: it lacks nothing

	// ---- a node by itself
	double storage_share(int node, Work work, protocol::Priority priority) const;
	// Of its core, for a step that it computes, that long after now: what the weights leave that it takes and
	// gives.
	double core_share_for_compute(int node, double after_s) const;
	const CopiesUnderWay &copies() const { return copies_; }

private:
	void add_logs();
	void add_first_copies();
	void add_loads();
	void add_steps();
	void add_replays(uint32_t request, int32_t last_step, const RecoveryRates::Step &step);
	void add_steps_being_made(const RecoveryRates::Step &step);
	std::vector<ResourceUse> uplink_uses(int node) const;
	std::vector<ResourceUse> storage_uses(int node) const;
	double storage_share_for(int node, double bytes_per_s) const;

	const RecoveryFacts &facts_;
	const CopiesUnderWay copies_;
	const std::map<int, LackedLog> lacked_logs_;  // by node
	// By node. on_uplink_: what it gives, which its storage reads first unless it is of the steps being made.
	std::map<int, std::vector<ResourceUse>> on_uplink_;
	std::map<int, std::vector<ResourceUse>> on_storage_;  // without what it reads to give
};

}  // namespace simulator
