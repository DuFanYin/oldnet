// A request's logs in a node's storage, one for each stage at which the node served the request. A log holds the values
// that the node's steps there took from others and made. Each value is written as soon as it is held. The logs are
// needed only until the tokens are made: they are dropped once the request's header has every token, or the request has
// ended.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/io/storage.h"

namespace protocol {

// With this many earlier steps not yet written whole, a node starts no step and waits for its storage. So the memory
// they take is bounded however slow the storage is (max_run_values relies on it). A storage that keeps up never blocks
// a step, because the writes of a log go before all other writes (StorageTier in io/storage.h).
constexpr int max_unwritten_steps = 2;

// The names of the values that each step puts in a log (logged_values).
struct LoggedNamesByStep {
	using Names = std::optional<std::vector<ValueName>>;  // nullopt: the request has no such step
	// What the names depend on besides the step. While the key is the same, so are the names of a step.
	struct Key {
		int32_t shard = no_shard;
		uint64_t storage_version = 0;  // HostedShard::storage_version
		bool operator==(const Key &) const = default;
	};
	Key key;
	std::function<Names(int32_t)> names;  // by step
};

// The values that were put in a log, without a list of all their names. Every value of every step through last_step_ is
// in, as the step's names were at that time. They are kept as spans: runs of steps whose names differ only in the step.
// Values of later steps are kept by name. Nothing is ever removed, because a log is dropped whole or not at all.
//
// advance goes from step to step, so a call costs only the steps it passes. When a step lacks a value, it is not looked
// at again until that value is put or the key changes.
class LoggedSteps {
public:
	bool has(const ValueName &name) const;
	void put(const ValueName &name);
	// Passes the steps that are complete by now, and returns the last one (before_first_step: none). When
	// verifying, it also looks again at a step that it would have skipped, which must still lack the same value.
	int32_t advance(const LoggedNamesByStep &log_names, const Verifier &verify);
	bool empty() const { return last_step_ == before_first_step && later_names_.empty(); }

private:
	struct StepSpan {
		int32_t first_step;
		std::vector<ValueName> names;  // one step's names, sorted, with the step set to 0
	};
	// Whether its step is at most last_step_ and had this name.
	bool is_in_span(const ValueName &name) const;
	// The first of these names that was not put. They are of a step past last_step_.
	std::optional<ValueName> first_missing(const std::vector<ValueName> &names) const;
	// Step last_step_ + 1 has these names, and all of them were put.
	void add_step(const std::vector<ValueName> &names);

	int32_t last_step_ = before_first_step;
	std::vector<StepSpan> spans_;  // ascending, without a gap from step 0 to last_step_
	std::set<ValueName> later_names_;
	// The value that step last_step_ + 1 was found to lack, with the names of key_ (nullopt: not known).
	std::optional<ValueName> missing_name_;
	CacheKey<LoggedNamesByStep::Key> key_;
};

// One log: which values were put in it, and which of them are not yet written. The list and what the storage is told
// change together, here and nowhere else. The partial sums of the stage's handoff are counted by shard, because only a
// shard's own nodes make them: a node that moved to another shard of the stage does not have the new shard's for the
// steps before. Table rows are counted apart too, and nobody is told how far they go: a backfilled log has none, and
// other nodes ask for them where the tables are stored.
class Log {
public:
	explicit Log(const LogId &id)
		: id_(id)
	{
	}
	const LogId &id() const { return id_; }

	void restore(const std::vector<ValueName> &names);  // at process start: what the storage holds
	// Hands the value to the storage, unless it was put before (the name determines the bytes, so they are the
	// same).
	void append(const ValueName &name, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &storage);
	void mark_written(const ValueName &name);
	void drop(NodeStorage &storage);  // drops the whole log, written or not

	bool contains(const ValueName &name) const;  // put, whether written or not
	bool is_unwritten(const ValueName &name) const { return unwritten_values_.count(name) > 0; }
	// The values put and not yet written, with their sizes in bytes.
	const std::map<ValueName, uint64_t> &unwritten_values() const { return unwritten_values_; }
	int count_unwritten_steps(int32_t before) const;  // steps before `before` with an unwritten value
	// Whether nothing of the value's group was put yet. The groups are the stage's shared values, each shard's
	// partial sums, and the table rows.
	bool is_first_of_group(const ValueName &name) const;
	bool empty() const;                               // it holds nothing that other nodes ask a log for
	std::vector<int32_t> partial_sum_shards() const;  // the shards whose partial sums it holds
	// How far the log is complete for a node on `shard`, which is a shard of the log's stage.
	LogProgress update_progress(int32_t shard, const LoggedNamesByStep &log_names, const Verifier &verify);

	uint64_t last_use = 0;  // Logs::use_count_ at the last use

private:
	// What the log holds of the value's group (is_first_of_group).
	LoggedSteps &group_of(const ValueName &name)
	{
		if (name.kind == ValueKind::table_rows)
			return table_rows_steps_;
		return name.kind == ValueKind::partial_sum ? partial_sum_steps_[name.stage_or_shard] : shared_steps_;
	}
	const LoggedSteps *find_group(const ValueName &name) const;  // nullptr: nothing put yet

	LogId id_;
	LoggedSteps shared_steps_;                          // the values that every node of the stage logs alike
	LoggedSteps table_rows_steps_;                      // the table rows, on a node whose storage lacked the tables
	std::map<int32_t, LoggedSteps> partial_sum_steps_;  // by shard: its partial sums of the handoff
	std::map<ValueName, uint64_t> unwritten_values_;
};

// The logs of a node. A log stays until RequestHeaders drops it (drop_logs_through), because a later run of the request
// replays it and other nodes may ask for its values. A value is read from the storage by one read at a time, whoever
// wants it.
class Logs {
public:
	// Called at process start. Skips the headers, which RequestHeaders::restore takes.
	void restore(const std::vector<StoredLog> &stored);
	// Puts a value in log `id` (Log::append), and creates the log if there is none.
	void put(const LogId &id, const ValueName &name, std::shared_ptr<const std::vector<char>> bytes,
		NodeStorage &storage);
	// Drops the logs of this request and of every earlier request of its requester, at all stages.
	void drop_logs_through(const RequestId &request, NodeStorage &storage);

	const std::map<LogId, Log> &all() const { return logs_; }
	std::vector<const Log *> by_last_use() const;  // the most recently used first
	const Log *find(const LogId &id) const;        // nullptr: none
	Log *find(const LogId &id);
	// The log that holds the value, written or not, at any stage (nullptr: none).
	const Log *find_log_with(const ValueName &name) const;
	int count_unwritten_steps() const;  // the steps with an unwritten value, over all logs
	// Changes when the set of logs changes, their order by last use, or the shards whose partial sums a log holds.
	// Whatever is derived from these is recomputed then.
	uint64_t version() const { return version_; }
	// Grows by one with each dropped log. Whoever has recorded that a value is held must check again when it
	// changes.
	uint64_t drop_version() const { return drop_version_; }

	// start_read starts reading a value from the storage, unless a read of it is in progress. Returns whether one
	// is in progress now (false: no log holds the value). step: a step of this node waits for the value.
	//
	// finish_read takes the storage's answer for log `id`. Returns false if the storage could not read a value that
	// the log still holds: then the storage can no longer be trusted (NodeStorage::wipe_and_restart). If the log
	// was dropped meanwhile, a failed read does not matter.
	bool start_read(const ValueName &name, bool is_for_step, NodeStorage &storage);
	bool is_reading(const ValueName &name) const { return reading_.count(name) > 0; }
	bool finish_read(const LogId &id, const ValueName &name, bool ok);

private:
	// Finds or creates the log, and marks it as the last used.
	Log &use_log(const LogId &id);

	std::map<LogId, Log> logs_;
	std::set<ValueName> reading_;
	uint64_t drop_version_ = 0;
	uint64_t use_count_ = 0;
	uint64_t version_ = 0;
};

// The shards whose values the node can provide from the logs in its storage. The most recently used log comes first. A
// log that holds partial sums of the handoff gives the shards they belong to. A log that holds none gives the first
// shard of its stage, which stands for the values all nodes of the stage log alike, unless the node is at home on that
// stage or on it now. shard: the shard the node is on (no_shard: none).
std::vector<int32_t> shards_with_logged_values(const Layout &layout, int32_t node, int32_t shard, const Logs &logs);

}  // namespace protocol
