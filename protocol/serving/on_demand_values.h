// What a lane's run does only when another node asks: it makes its shard's partial sum for the head's all-reduce, and
// it gets the tokens that table rows of its storage still lack. A job lasts from the first ask until the value is made,
// or the last token is here, or until no node has asked for it for a timeout.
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

// A value that was asked for and waits for its inputs. The job of a partial sum ends once it is made: then the run
// holds it (RunValues::RetainReason::on_demand). The job of table rows ends once their tokens are here: from then on
// they are read from the storage for whoever asks, like a logged value or a range of weights (LocalValues), and are not
// jobs.
struct OnDemandJob {
	uint64_t last_asked_at = 0;
	int32_t last_asker = no_node;  // the last node that asked: the missing inputs are asked of it
};

class OnDemandValues {
public:
	OnDemandValues(const Lane &lane, const HostedShard &hosted_shard, ComputeSide &compute)
		: lane_(lane),
		  hosted_shard_(hosted_shard),
		  compute_(compute)
	{
	}

	// Whether the run makes this value on demand: the current shard's partial sum for the head's all-reduce, at a
	// stage before the last. False until the request itself is here.
	bool can_produce(const ValueName &name) const;
	// Whether these are table rows of the run's request that the storage can read now, or that lack a token before
	// it can: it holds the tables, and the request itself is here. Of a value of another kind neither is true.
	bool can_read_rows(const ValueName &name) const;
	bool lacks_row_tokens(const ValueName &name) const;
	// The inputs of the value that the run may lack. For the partial sum: the last stage's output of the step. For
	// table rows: the tokens that are missing.
	std::vector<ValueName> inputs_of(const ValueName &name) const;
	const std::map<ValueName, OnDemandJob> &all() const { return jobs_; }
	bool has_job(const ValueName &name) const { return jobs_.count(name) > 0; }
	// Grows when a job is added or removed, or gets another asker.
	uint64_t version() const { return version_; }
	std::vector<int32_t> asked_head_steps() const;  // the steps whose partial sum for the head is a job

	// Node `asker` asks for a value. If the value was made on demand and is in memory, it is kept for another
	// timeout. Otherwise it becomes a job, or the job's timeout starts again, and `asker` is the job's asker: an
	// earlier one may no longer want the value, and the inputs are asked of a node that does. Does nothing if the
	// run neither makes the value nor lacks a token of it.
	void record_ask(const ValueName &name, int32_t asker, uint64_t now);
	// Gives the compute side a partial sum for the head that has its input. Removes the jobs of those that the run
	// can no longer make.
	void start_ready_jobs();
	// Ends the jobs of the table rows that can be read by now, and returns their names. The caller has them read.
	std::vector<ValueName> take_readable_rows();
	// Has the storage read these table rows. false: they cannot be read now (can_read_rows).
	bool start_rows_read(const ValueName &rows, NodeStorage &storage) const;
	// The compute side made a step's partial sum for the head: the job ends, and the value is kept while nodes ask
	// for it, counted from now. Returns its name; the caller stores it (Lane::store_on_demand_value). It belongs to
	// the shard whose weights are loaded, even if the node has moved to another shard or dropped its KV cache since
	// the ask.
	ValueName finish_head(int32_t step, uint64_t now);
	// Removes the jobs that no node has asked for within the timeout. Returns the names of the made values that no
	// node has asked for within the timeout, sorted; the caller drops them (Lane::drop_on_demand_values).
	std::vector<ValueName> take_expired(uint64_t now, uint64_t timeout, const Verifier &verify);

	// Memory budget: per step a partial sum of the head, held while it is asked for
	// (RunValues::RetainReason::on_demand), and for each stage with tables the job of the step's rows while they
	// lack a token, which has no bytes of its own. One node of each shard of a stage asks this node
	// (Placement::counterpart), for its next fetch_ahead_steps steps.
	static uint64_t max_memory_bytes(const Layout &layout)
	{
		const uint64_t steps = (uint64_t)layout.P * fetch_ahead_steps;
		const uint64_t head_partial_sums = steps * (local_argmax_bytes + value_overhead_bytes);
		const uint64_t row_jobs = (uint64_t)layout.table_stages.size() * steps * value_overhead_bytes;
		return head_partial_sums + row_jobs;
	}

private:
	// The partial sum for the head that the compute side is making. It uses no KV cache, so dropping the KV cache
	// does not end it. It uses the loaded weights, so another load ends it: the compute side answers nothing that
	// was asked before a load.
	struct OnDemandHead {
		uint32_t load_epoch = 0;
		int32_t step = no_step;
	};

	// The run's request is here, the step is one of its steps, and the storage holds the tables of these rows.
	bool stores_tables_of(const ValueName &rows) const;
	void start_head(const ValueName &partial_sum);
	void drop_expired_jobs(uint64_t now, uint64_t timeout, const Verifier &verify);
	std::vector<ValueName> take_expired_values(uint64_t now, uint64_t timeout, const Verifier &verify);

	const Lane &lane_;
	const HostedShard &hosted_shard_;
	ComputeSide &compute_;
	std::map<ValueName, OnDemandJob> jobs_;
	uint64_t version_ = 0;
	EarliestExpiry asked_since_;              // the earliest last ask among the jobs
	std::map<ValueName, uint64_t> produced_;  // the made values that are kept, with their last ask
	EarliestExpiry produced_since_;           // the earliest of those asks
	OnDemandHead head_in_progress_;
};

}  // namespace protocol
