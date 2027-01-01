// The logs of requests in a node's storage, one for each request and stage. A log holds the values that the node's
// steps took from others and produced there, and those it backfilled (is_logged). Each is handed to the storage as soon
// as it is held.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "common/enum_array.h"
#include "common/find_in.h"
#include "protocol/base/bytes.h"
#include "protocol/base/cached.h"
#include "protocol/base/graph.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/io/storage.h"

namespace protocol {

// With this many earlier steps not yet written whole, a node starts no step and waits for its storage. So the memory
// they take is bounded however slow the storage is (max_run_values). Two: one step is being written while the next is
// computed, and a second one unwritten means that the storage is a whole step behind.
constexpr int max_unwritten_steps = 2;

// Why a value is put in a log. It says what waits for the write, and what bounds the memory until then.
// - step: the node takes the value for one of its next steps, or produced it. The next step waits for these writes
//   (max_unwritten_steps).
// - backfill: the log lacks a step that others hold. The value is of use from memory already, and only more backfill
//   waits for the write (RequestRun::log_values_to_fetch).
// - snapshot: pulled with a snapshot. Only more of these wait (Snapshots::values_to_fetch), and the pull with them, so
//   they are written in turn with what loads. At most max_fetched_names of them wait to be written.
enum class LoggedFor : uint8_t { step, backfill, snapshot };
constexpr Priority log_write_priority_of(LoggedFor logged_for)
{
	switch (logged_for) {
	case LoggedFor::step:
		return log_write_priority;
	case LoggedFor::backfill:
	case LoggedFor::snapshot:
		return Priority::background;
	}
	return log_write_priority;
}

// The names of the values that each step puts in a log (logged_values).
struct LoggedNamesByStep {
	using Names = std::optional<std::vector<ValueName>>;  // nullopt: the request has no such step
	// What the names depend on besides the step.
	struct Key {
		int32_t shard = no_shard;
		uint64_t storage_version = 0;  // HostedShard::storage_version
		bool operator==(const Key &) const = default;
	};
	Key key;
	std::function<Names(int32_t)> names;  // by step
	// Whether another log of the request holds the value (Logs::update_progress; empty: none does).
	std::function<bool(const ValueName &)> is_in_another_log = {};
};

// The names of the values put in one group of a log (Log::is_first_of_group), in little memory however long the request
// is: the steps that advance() has passed as spans, every other name by itself. A passed step keeps the names that it
// had when it was passed and that were put here.
class LoggedSteps {
public:
	bool has(const ValueName &name) const;
	void put(const ValueName &name);
	// Passes the steps that are complete by now, and returns the last step passed (before_first_step: none). A step
	// that lacks a value is looked at again only once that value is put, here or in another log, or the key
	// changes.
	int32_t advance(const LoggedNamesByStep &log_names, const Verifier &verify);
	bool empty() const { return last_step_ == before_first_step && names_outside_spans_.empty(); }

private:
	struct StepSpan {
		int32_t first_step;
		std::vector<ValueName> names;  // one step's names, sorted, with the step set to 0
	};
	// Whether its step was passed and had this name.
	bool is_in_span(const ValueName &name) const;
	// Whether the value, of a step not passed yet, was put neither here nor in another log.
	bool is_missing(const ValueName &name, const LoggedNamesByStep &log_names) const;
	// The first of these names, all of one step, that is missing (nullopt: none).
	std::optional<ValueName> first_missing(
		const std::vector<ValueName> &names, const LoggedNamesByStep &log_names) const;
	// Passes step last_step_ + 1. It has these names, and none is missing.
	void add_step(const std::vector<ValueName> &names);

	int32_t last_step_ = before_first_step;
	std::vector<StepSpan> spans_;  // ascending, without a gap from step 0 to last_step_
	// Put, but in no span: names of steps not passed yet, and names that a passed step did not have.
	std::set<ValueName> names_outside_spans_;
	// The value that step last_step_ + 1 was found to lack, with the names of key_ (nullopt: not known).
	std::optional<ValueName> missing_name_;
	CacheKey<LoggedNamesByStep::Key> key_;
};

// One log. Its values are counted in groups, each as far as it goes: the values that every node of the stage logs
// alike; the partial sums of the handoff by shard, because only a shard's own nodes produce them; and the table rows,
// because a backfilled log has none.
class Log {
public:
	explicit Log(const LogId &id)
		: id_(id)
	{
	}
	const LogId &id() const { return id_; }

	void restore(const std::vector<ValueName> &names);  // at process start: what the storage holds
	// Hands the value to the storage, unless it was put before.
	void append(
		const ValueName &name, SharedBytes bytes, NodeStorage &storage, LoggedFor logged_for = LoggedFor::step);
	// The storage has written a value. Ignored if the log does not wait for it.
	void record_written(const ValueName &name);
	void drop(NodeStorage &storage);  // written or not

	bool contains(const ValueName &name) const;  // put, whether written or not
	bool is_unwritten(const ValueName &name) const
	{
		return std::ranges::any_of(
			unwritten_values_.items, [&](const UnwrittenValues &values) { return values.contains(name); });
	}
	// The values put and not yet written, with their sizes in bytes.
	using UnwrittenValues = std::map<ValueName, uint64_t>;
	const UnwrittenValues &unwritten_values(LoggedFor logged_for) const { return unwritten_values_[logged_for]; }
	std::set<int32_t> unwritten_steps(LoggedFor logged_for) const;  // the steps with one put for this
	std::set<int32_t> unwritten_steps() const;                      // for a step or as backfill
	// Whether nothing of the value's group was put yet.
	bool is_first_of_group(const ValueName &name) const;
	bool empty() const;  // it holds nothing, or table rows alone
	bool has_shared_values() const { return !shared_steps_.empty(); }
	// The node was on the log's stage: a value was put for a step or as backfill. After a restart it does not say.
	bool is_of_own_steps() const { return is_of_own_steps_; }
	std::vector<int32_t> partial_sum_shards() const;  // the shards whose partial sums it holds
	// How far the log has the handoff's partial sums of `shard` without a gap from step 0 (before_first_step:
	// none), of a request of step_count steps: a snapshot of the shard is installed only that far.
	int32_t partial_sums_through(int32_t shard, int32_t step_count, const Verifier &verify);
	// How far the log, with what the request's other logs hold, is complete for a node on `shard`, which is a shard
	// of the log's stage.
	LogProgress update_progress(int32_t shard, const LoggedNamesByStep &log_names, const Verifier &verify);

private:
	friend class Logs;
	uint64_t last_use_ = 0;  // Logs::use_count_ at the last use
	LoggedSteps &group_of(const ValueName &name)
	{
		if (name.kind == ValueKind::table_rows)
			return table_rows_steps_;
		return name.kind == ValueKind::partial_sum ? partial_sum_steps_[name.shard()] : shared_steps_;
	}
	const LoggedSteps *find_group(const ValueName &name) const;  // nullptr: nothing put yet

	LogId id_;
	LoggedSteps shared_steps_;  // the values that every node of the stage logs alike
	LoggedSteps table_rows_steps_;
	std::map<int32_t, LoggedSteps> partial_sum_steps_;  // by shard: its partial sums of the handoff
	common::EnumArray<LoggedFor, UnwrittenValues, 3> unwritten_values_;
	bool is_of_own_steps_ = false;
};

// The logs of a node. A log stays until RequestHeaders drops it (drop_logs_through): a later run of the request replays
// it, and other nodes ask for its values.
class Logs {
public:
	// Called at process start. Skips the headers, which RequestHeaders::restore takes.
	void restore(const std::vector<StoredLog> &stored);
	// Puts a value in log `id` (Log::append), which it creates if there is none. A value that a log of the request
	// holds already is not written again, whichever stage's log it is.
	void put(const LogId &id, const ValueName &name, SharedBytes bytes, NodeStorage &storage,
		LoggedFor logged_for = LoggedFor::step);
	// Drops the logs of this request and of every earlier request of its requester, at all stages.
	void drop_logs_through(const RequestId &request, NodeStorage &storage);

	const std::map<LogId, Log> &all() const { return logs_; }
	std::vector<const Log *> by_last_use() const;  // the one last put into comes first
	// nullptr: none
	template <class Self> auto *find(this Self &self, const LogId &id) { return common::find_in(self.logs_, id); }
	// The log that holds the value, written or not, at any stage (nullptr: none).
	const Log *find_log_with(const ValueName &name) const;
	// Log::update_progress of log `id` with the request's other logs counted: a node that came from the next stage
	// has this stage's outputs in the log that it left, and is not to fetch them again.
	LogProgress update_progress(
		const LogId &id, int32_t shard, LoggedNamesByStep log_names, const Verifier &verify);
	// How far the values of Graph::shared_log_values (log_names) are in the request's logs, `id` its stage's.
	int32_t shared_values_through(const LogId &id, LoggedNamesByStep log_names, const Verifier &verify);
	int count_unwritten_steps() const;          // steps with an unwritten value, counted once in each log
	int count_unwritten_pulled_values() const;  // those pulled with snapshots, of every log
	// Grows with every change that can change the answer of shards_with_logged_values: of the set of logs, of their
	// order by last use, of which groups of a log have a value, and of Log::is_of_own_steps.
	uint64_t version() const { return version_; }
	// Grows by one with each dropped log. Whoever has recorded that a log holds a value must check again then.
	uint64_t drop_version() const { return drop_version_; }
	// Grows with every value put and every log dropped: while it stays, the logs hold the same values.
	uint64_t held_version() const { return held_version_; }

	// Starts reading a value from the storage, unless a read of it is in progress at this priority or a higher one.
	// Otherwise both go on, and whoever waits takes the first. False: no log holds the value.
	bool start_read(const ValueName &name, Priority priority, NodeStorage &storage);
	bool is_reading(const ValueName &name, Priority priority) const
	{
		const Priority *read_at = common::find_in(reading_, name);
		return read_at && *read_at <= priority;
	}
	// The storage has answered a read from log `id`. False: it could not read a value that the log still holds, so
	// it can no longer be trusted (NodeStorage::wipe_and_restart).
	bool finish_read(const LogId &id, const ValueName &name, bool ok);

private:
	// Finds or creates the log, and marks it as the last used.
	Log &use_log(const LogId &id);
	bool is_in_another_log(const LogId &id, const ValueName &name) const;

	std::map<LogId, Log> logs_;
	std::map<ValueName, Priority> reading_;  // the highest priority at which a read is in progress
	uint64_t drop_version_ = 0;
	uint64_t held_version_ = 0;
	uint64_t use_count_ = 0;
	uint64_t version_ = 0;
};

// The shards whose values the node can provide from its logs, the log used last first. A log with partial sums of the
// handoff gives their shards. Any other that is not empty gives the first shard of its stage, for the values that all
// nodes of the stage log alike. A stage that the node is at home on or is on now is left out then, because the node is
// asked for its values anyway. shard: the shard the node is on (no_shard: none).
//
// In a group that takes snapshots, the shards that the layout has the node store are left out: their partial sums come
// with their snapshots, and whoever fills a log with one asks the nodes that store the shard (Holders::candidates_of).
// But for its home shard: a step may wait for a value that a node computed there, and finds it by this alone. Left out,
// too, is a log that came with snapshots alone (not Log::is_of_own_steps): whoever lacks a log asks the nodes that
// store its shard whether they have it (CatchUp::update).
std::vector<int32_t> shards_with_logged_values(
	const Layout &layout, const GroupConfig &group_config, int32_t node, int32_t shard, const Logs &logs);

}  // namespace protocol
