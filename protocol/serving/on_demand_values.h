// The values that a lane's run makes only when another node asks: its shard's partial sum for the head's all-reduce,
// and a step's table rows from the tables in its storage. A job lasts from the first ask until the value is made, or
// until no node has asked for it for a timeout.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/reduce.h"
#include "protocol/io/compute.h"
#include "protocol/io/storage.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/run_values.h"

namespace protocol {

// A value that was asked for and is not made yet. Once it is made, the run holds it
// (RunValues::RetainReason::on_demand) and the job ends. Values that the node only reads from its logs, weights or
// tables are not jobs.
struct OnDemandJob {
	bool is_reading = false;  // the storage is reading the table rows
	uint64_t last_asked_at = 0;
	int32_t last_asker = no_node;  // the last node that asked: the missing inputs are asked of it
};

class OnDemandValues {
public:
	// Where a value that the run does not hold comes from when a node asks for it.
	// - none: the run does not make it.
	// - from_storage: the storage reads it. These are table rows whose tokens are all here.
	// - from_inputs: it is made from inputs that the run takes from other nodes.
	enum class Source : uint8_t { none, from_storage, from_inputs };

	OnDemandValues(const Lane &lane, const HostedShard &hosted_shard, ComputeSide &compute, NodeStorage &storage)
		: lane_(lane),
		  hosted_shard_(hosted_shard),
		  compute_(compute),
		  storage_(storage)
	{
	}

	// Whether the run makes this value on demand: the current shard's partial sum for the head's all-reduce, at a
	// stage before the last; or table rows, from tables in the node's storage. False until the request itself is
	// here.
	bool can_produce(const ValueName &name) const;
	Source source_of(const ValueName &name) const;
	// The inputs of the value that the run may lack. For the partial sum: the last stage's output of the step. For
	// table rows: the tokens that are missing.
	std::vector<ValueName> inputs_of(const ValueName &name) const;
	const std::map<ValueName, OnDemandJob> &all() const { return jobs_; }
	bool has_job(const ValueName &name) const { return jobs_.count(name) > 0; }
	// Grows by one when a job is added or removed, starts reading, or gets another asker.
	uint64_t version() const { return version_; }
	std::vector<int32_t> asked_head_steps() const;  // the steps whose partial sum for the head is a job

	// Node `asker` asks for a value. If the value was made on demand and is in memory, it is kept for another
	// timeout. Otherwise it becomes a job, or the job's timeout starts again, and `asker` is the job's asker: an
	// earlier one may no longer want the value, and the inputs are asked of a node that does. Does nothing if the
	// run does not make the value.
	void record_ask(const ValueName &name, int32_t asker, uint64_t now);
	// Makes a job of the table rows that the lane's own next step lacks, with this node as the asker. This is for a
	// storage that got its tables after the weights were loaded (Lane::find_missing_rows). Returns false if no job
	// was added: the storage does not hold the tables, or the job is there already.
	bool start_own_rows_job(const ValueName &rows, uint64_t now);
	// Starts each job that has its inputs: gives a partial sum for the head to the compute side, and table rows to
	// the storage. Removes a job that the run can no longer make.
	void start_ready_jobs();
	// The compute side made a step's partial sum for the head. Returns its name. It belongs to the shard whose
	// weights are loaded, even if the node has moved to another shard or dropped its KV cache since the ask.
	ValueName finish_head(int32_t step, uint64_t now);
	// The value is made: the job ends, and the value is kept while nodes ask for it, counted from now. The caller
	// stores it (Lane::store_on_demand_value).
	void finish_job(const ValueName &name, uint64_t now);
	// Removes the jobs that no node has asked for within the timeout, except those being read. Returns the names of
	// the made values that no node has asked for within the timeout, sorted; the caller drops them
	// (Lane::drop_on_demand_values).
	std::vector<ValueName> take_expired(uint64_t now, uint64_t timeout, const Verifier &verify);

	// Memory budget: the made values that the run holds while they are asked for
	// (RunValues::RetainReason::on_demand). Per step a partial sum of the head, and for each stage with tables the
	// rows of one step, which has at most `tokens` tokens. One node of each shard of a stage asks this node
	// (Placement::counterpart), for its next fetch_ahead_steps steps.
	static uint64_t max_memory_bytes(const Layout &layout, int tokens, const BytesPerToken &bytes_per_token)
	{
		const uint64_t chunk_tokens = (uint64_t)std::max(tokens, 1);
		const uint64_t steps = (uint64_t)layout.P * fetch_ahead_steps;
		const uint64_t head_partial_sums = steps * (local_argmax_bytes + value_overhead_bytes);
		const uint64_t rows = (uint64_t)layout.table_stages.size() * steps *
			(chunk_tokens * bytes_per_token.rows_for_peers + value_overhead_bytes);
		return head_partial_sums + rows;
	}

private:
	// The partial sum for the head that the compute side is making. It uses no KV cache, so dropping the KV cache
	// does not end it. It uses the loaded weights, so another load ends it: the compute side answers nothing that
	// was asked before a load.
	struct OnDemandHead {
		uint32_t load_epoch = 0;
		int32_t step = no_step;
	};

	void start_head(const ValueName &partial_sum);
	void start_row_read(const ValueName &rows, OnDemandJob &job);
	void drop_expired_jobs(uint64_t now, uint64_t timeout, const Verifier &verify);
	std::vector<ValueName> take_expired_values(uint64_t now, uint64_t timeout, const Verifier &verify);

	const Lane &lane_;
	const HostedShard &hosted_shard_;
	ComputeSide &compute_;
	NodeStorage &storage_;
	std::map<ValueName, OnDemandJob> jobs_;
	uint64_t version_ = 0;
	EarliestExpiry asked_since_;              // the earliest last ask among the jobs that are not being read
	std::map<ValueName, uint64_t> produced_;  // the made values that are kept, with their last ask
	EarliestExpiry produced_since_;           // the earliest of those asks
	OnDemandHead head_in_progress_;
};

}  // namespace protocol
