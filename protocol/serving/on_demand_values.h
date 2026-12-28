// What a lane's run does only when another node asks: it produces its shard's partial sum for the head's all-reduce,
// and it gets the tokens that table rows of its storage still lack.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/io/compute.h"
#include "protocol/io/storage.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/run_values.h"

namespace protocol {

// A value that was asked for. The job ends when the partial sum is produced or can no longer be produced, when the
// tokens of the table rows are here, or when no node has asked for a timeout.
struct OnDemandJob {
	uint64_t last_asked_at = 0;
	int32_t last_asker = no_node;  // the missing inputs are asked of it
};

class OnDemandValues {
public:
	OnDemandValues(const RequestRun &run, const HostedShard &hosted_shard, ComputeSide &compute)
		: run_(run),
		  hosted_shard_(hosted_shard),
		  compute_(compute)
	{
	}

	// Whether the run produces this value on demand: the current shard's partial sum for the head's all-reduce, at
	// a stage before the last. False until the request itself is here, and for a name of another request.
	bool can_produce(const ValueName &name) const;
	// Whether these are table rows of the run's request, from tables that the storage holds, whose tokens are all
	// here (can_read_rows) or not yet (is_missing_row_tokens). Both are false until the request itself is here, and
	// for a value of another kind.
	bool can_read_rows(const ValueName &name) const;
	bool is_missing_row_tokens(const ValueName &name) const;
	// The inputs of the value that the run may lack: for the partial sum the last stage's output of the step, for
	// table rows the tokens that are missing.
	std::vector<ValueName> inputs_of(const ValueName &name) const;
	const std::map<ValueName, OnDemandJob> &all() const { return jobs_; }
	// Grows when a job is added or removed, or gets another asker.
	uint64_t version() const { return version_; }
	std::vector<int32_t> asked_head_steps() const;  // the steps whose partial sum for the head is a job

	// Node `asker` asks for a value. If the value was produced on demand and is in memory, it is kept for another
	// timeout. Otherwise it becomes a job, or the job's timeout starts again, and `asker` is the job's asker: an
	// earlier one may no longer want the value. Does nothing if the run neither produces the value nor lacks a
	// token of it.
	void record_ask(const ValueName &name, int32_t asker, uint64_t now);
	// Has the compute side produce a partial sum for the head whose input is here, one at a time. Removes the jobs
	// of those that the run can no longer produce.
	void start_ready_jobs();
	// Ends the jobs of the table rows that can be read by now, and returns their names. The caller has them read
	// (start_rows_read).
	std::vector<ValueName> take_readable_rows();
	// Has the storage read these table rows. false: they cannot be read now (can_read_rows).
	bool start_rows_read(const ValueName &rows, NodeStorage &storage) const;
	// The compute side has produced a step's partial sum for the head. The job ends, and the value is kept while
	// nodes ask for it, counted from now. Returns its name, for RequestRun::put_on_demand_value. It is of the shard
	// whose weights are loaded, even if the node has moved to another one since. Requires loaded weights.
	ValueName finish_head(int32_t step, uint64_t now);
	// Removes the jobs that no node has asked for within the timeout. Returns the names, sorted, of the produced
	// values of which the same is true: the caller drops them (RequestRun::drop_on_demand_values).
	std::vector<ValueName> take_expired(uint64_t now, uint64_t timeout, const Verifier &verify);

	// Memory budget: for each step a partial sum of the head, and for each stage with tables a job of the step's
	// rows. One node of each shard of a stage asks this node (Placement::counterpart), for its next
	// fetch_ahead_steps steps.
	static uint64_t max_memory_bytes(const Layout &layout);

private:
	// The partial sum for the head that the compute side is producing (no_step: none). A load of weights ends it
	// without an answer, so it counts in its load epoch alone.
	struct OnDemandHead {
		uint32_t load_epoch = 0;
		int32_t step = no_step;
	};

	// The run's request is here, the step is one of its steps, and the storage holds the tables of these rows.
	bool stores_tables_of(const ValueName &rows) const;
	void start_head(const ValueName &partial_sum);
	void drop_expired_jobs(uint64_t now, uint64_t timeout, const Verifier &verify);
	std::vector<ValueName> take_expired_values(uint64_t now, uint64_t timeout, const Verifier &verify);

	const RequestRun &run_;
	const HostedShard &hosted_shard_;
	ComputeSide &compute_;
	std::map<ValueName, OnDemandJob> jobs_;
	uint64_t version_ = 0;
	EarliestExpiry asked_since_;              // the earliest last ask among the jobs
	std::map<ValueName, uint64_t> produced_;  // the produced values that are kept, with their last ask
	EarliestExpiry produced_since_;           // the earliest of those asks
	OnDemandHead head_in_progress_;
};

}  // namespace protocol
