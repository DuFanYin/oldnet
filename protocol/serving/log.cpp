#include "protocol/serving/log.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <utility>

namespace protocol {

namespace {

ValueName of_step_0(ValueName name)
{
	name.step = 0;
	return name;
}

// Of each step's names, those for which is_wanted(name) is true. names_of(step) refers to a step's names, and must
// outlive the result. Only the names wanted are copied.
template <class NamesOf, class IsWanted>
LoggedNamesByStep pick(const LoggedNamesByStep::Key &key, const NamesOf &names_of, IsWanted is_wanted)
{
	return LoggedNamesByStep{ key, [&names_of, is_wanted](int32_t step) -> LoggedNamesByStep::Names {
		const LoggedNamesByStep::Names &names = names_of(step);
		if (!names)
			return std::nullopt;
		std::vector<ValueName> picked;
		std::copy_if(names->begin(), names->end(), std::back_inserter(picked), is_wanted);
		return picked;
	} };
}

}  // namespace

// ---- which values were put in a log

bool LoggedSteps::is_in_span(const ValueName &name) const
{
	if (name.step < 0 || name.step > last_step_)
		return false;
	const auto next = std::upper_bound(spans_.begin(), spans_.end(), name.step,
		[](int32_t step, const StepSpan &span) { return step < span.first_step; });
	if (next == spans_.begin())
		return false;
	const std::vector<ValueName> &names = std::prev(next)->names;
	return std::binary_search(names.begin(), names.end(), of_step_0(name));
}

bool LoggedSteps::has(const ValueName &name) const { return is_in_span(name) || names_outside_spans_.count(name) > 0; }

void LoggedSteps::put(const ValueName &name)
{
	if (!is_in_span(name))
		names_outside_spans_.insert(name);
}

std::optional<ValueName> LoggedSteps::first_missing(const std::vector<ValueName> &names) const
{
	const auto missing = std::find_if(
		names.begin(), names.end(), [&](const ValueName &name) { return !names_outside_spans_.count(name); });
	return missing == names.end() ? std::nullopt : std::optional(*missing);
}

void LoggedSteps::add_step(const std::vector<ValueName> &names)
{
	std::vector<ValueName> names_at_step_0;
	for (const ValueName &name : names) {
		names_outside_spans_.erase(name);
		names_at_step_0.push_back(of_step_0(name));
	}
	std::sort(names_at_step_0.begin(), names_at_step_0.end());
	names_at_step_0.erase(std::unique(names_at_step_0.begin(), names_at_step_0.end()), names_at_step_0.end());
	last_step_++;
	if (spans_.empty() || spans_.back().names != names_at_step_0)
		spans_.push_back(StepSpan{ .first_step = last_step_, .names = std::move(names_at_step_0) });
}

int32_t LoggedSteps::advance(const LoggedNamesByStep &log_names, const Verifier &verify)
{
	const bool is_still_missing =
		missing_name_ && key_.matches(log_names.key) && !names_outside_spans_.count(*missing_name_);
	if (is_still_missing) {
		const auto is_same_missing = [&] {
			const LoggedNamesByStep::Names names = log_names.names(last_step_ + 1);
			return names && first_missing(*names) == missing_name_;
		};
		verify.check(
			is_same_missing, "the first value missing for a log's next step is not the one found before");
		return last_step_;
	}
	missing_name_.reset();
	while (const LoggedNamesByStep::Names names = log_names.names(last_step_ + 1)) {
		missing_name_ = first_missing(*names);
		if (missing_name_) {
			key_.set(log_names.key);
			break;
		}
		add_step(*names);
	}
	return last_step_;
}

// ---- one log

const LoggedSteps *Log::find_group(const ValueName &name) const
{
	if (name.kind == ValueKind::table_rows)
		return &table_rows_steps_;
	if (name.kind != ValueKind::partial_sum)
		return &shared_steps_;
	const auto found = partial_sum_steps_.find(name.shard());
	return found == partial_sum_steps_.end() ? nullptr : &found->second;
}

void Log::restore(const std::vector<ValueName> &names)
{
	for (const ValueName &name : names)
		group_of(name).put(name);
}

void Log::append(const ValueName &name, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &storage)
{
	if (contains(name))
		return;
	const uint64_t size = bytes->size();
	storage.append_log(id_, name, std::move(bytes));
	unwritten_values_.emplace(name, size);
	group_of(name).put(name);
}

void Log::record_written(const ValueName &name) { unwritten_values_.erase(name); }

void Log::drop(NodeStorage &storage)
{
	storage.drop_log(id_);
	shared_steps_ = {};
	table_rows_steps_ = {};
	partial_sum_steps_.clear();
	unwritten_values_.clear();
}

bool Log::contains(const ValueName &name) const
{
	const LoggedSteps *group = find_group(name);
	return group && group->has(name);
}

int Log::count_unwritten_steps(int32_t before) const
{
	std::set<int32_t> steps;
	for (const auto &[name, bytes] : unwritten_values_)
		if (name.step < before)
			steps.insert(name.step);
	return (int)steps.size();
}

bool Log::is_first_of_group(const ValueName &name) const
{
	const LoggedSteps *group = find_group(name);
	return !group || group->empty();
}

bool Log::empty() const { return shared_steps_.empty() && partial_sum_shards().empty(); }

std::vector<int32_t> Log::partial_sum_shards() const
{
	std::vector<int32_t> shards;
	for (const auto &[shard, steps] : partial_sum_steps_)
		if (!steps.empty())
			shards.push_back(shard);
	return shards;
}

LogProgress Log::update_progress(int32_t shard, const LoggedNamesByStep &log_names, const Verifier &verify)
{
	// Asked twice in a row for the same step, it computes the names once.
	std::optional<int32_t> last_step;
	LoggedNamesByStep::Names last_names;
	const auto names_of = [&](int32_t step) -> const LoggedNamesByStep::Names & {
		if (last_step != step) {
			last_names = log_names.names(step);
			last_step = step;
		}
		return last_names;
	};

	const LoggedNamesByStep shared_names = pick(log_names.key, names_of, [](const ValueName &name) {
		return name.kind != ValueKind::partial_sum && name.kind != ValueKind::table_rows;
	});
	const LoggedNamesByStep partial_sum_names = pick(log_names.key, names_of, [shard](const ValueName &name) {
		return name.kind == ValueKind::partial_sum && name.shard() == shard;
	});
	const LoggedNamesByStep table_rows_names =
		pick(log_names.key, names_of, [](const ValueName &name) { return name.kind == ValueKind::table_rows; });

	LogProgress progress;
	progress.shared_through = shared_steps_.advance(shared_names, verify);
	// The partial sums, and the table rows below, are looked at only once one was put, because at a stage where no
	// step has any, every step would count as complete.
	if (const auto partial_sums = partial_sum_steps_.find(shard); partial_sums != partial_sum_steps_.end())
		progress.partial_sums_through = partial_sums->second.advance(partial_sum_names, verify);
	// advances only so that the names are kept as spans
	if (!table_rows_steps_.empty())
		table_rows_steps_.advance(table_rows_names, verify);
	return progress;
}

// ---- the logs of a node

void Logs::restore(const std::vector<StoredLog> &stored)
{
	for (const StoredLog &log : stored)
		if (!is_header_log(log.id))
			use_log(log.id).restore(log.names);
}

Log &Logs::use_log(const LogId &id)
{
	Log &log = logs_.try_emplace(id, id).first->second;
	const bool was_last_used = use_count_ > 0 && log.last_use == use_count_;
	if (!was_last_used)
		version_++;
	log.last_use = ++use_count_;
	return log;
}

void Logs::put(
	const LogId &id, const ValueName &name, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &storage)
{
	Log &log = use_log(id);
	if (log.is_first_of_group(name))
		version_++;
	log.append(name, std::move(bytes), storage);
}

void Logs::drop_logs_through(const RequestId &request, NodeStorage &storage)
{
	const auto has_ended = [&](const LogId &id) {
		return id.request.requester == request.requester && id.request.number <= request.number;
	};
	auto it = logs_.lower_bound(LogId{ RequestId{ request.requester, 0 }, no_stage });
	while (it != logs_.end() && has_ended(it->first)) {
		it->second.drop(storage);
		it = logs_.erase(it);
		drop_version_++;
		version_++;
	}
}

std::vector<const Log *> Logs::by_last_use() const
{
	std::vector<const Log *> logs;
	for (const auto &[id, log] : logs_)
		logs.push_back(&log);
	std::sort(logs.begin(), logs.end(), [](const Log *a, const Log *b) { return a->last_use > b->last_use; });
	return logs;
}

const Log *Logs::find(const LogId &id) const
{
	const auto found = logs_.find(id);
	return found == logs_.end() ? nullptr : &found->second;
}

Log *Logs::find(const LogId &id)
{
	const auto found = logs_.find(id);
	return found == logs_.end() ? nullptr : &found->second;
}

const Log *Logs::find_log_with(const ValueName &name) const
{
	if (!name.request)
		return nullptr;
	auto it = logs_.lower_bound(LogId{ name.request, no_stage });
	for (; it != logs_.end() && it->first.request == name.request; ++it)
		if (it->second.contains(name))
			return &it->second;
	return nullptr;
}

int Logs::count_unwritten_steps() const
{
	int steps = 0;
	for (const auto &[id, log] : logs_)
		steps += log.count_unwritten_steps(INT32_MAX);
	return steps;
}

bool Logs::start_read(const ValueName &name, bool is_for_step, NodeStorage &storage)
{
	if (is_reading(name))
		return true;
	const Log *log = find_log_with(name);
	if (!log)
		return false;
	storage.read_log(log->id(), name, is_for_step);
	reading_.insert(name);
	return true;
}

bool Logs::finish_read(const LogId &id, const ValueName &name, bool ok)
{
	reading_.erase(name);
	const Log *log = find(id);
	return ok || !log || !log->contains(name);
}

// ---- the shards whose values the logs still hold

std::vector<int32_t> shards_with_logged_values(const Layout &layout, int32_t node, int32_t shard, const Logs &logs)
{
	const int home_stage = layout.stage(layout.home_shard(node));
	const int current_stage = shard != no_shard ? layout.stage(shard) : no_stage;
	std::vector<int32_t> shards;
	for (const Log *log : logs.by_last_use()) {
		const std::vector<int32_t> partial_sum_shards = log->partial_sum_shards();
		shards.insert(shards.end(), partial_sum_shards.begin(), partial_sum_shards.end());
		const int stage = log->id().stage;
		const bool is_own_stage = stage == home_stage || stage == current_stage;
		if (partial_sum_shards.empty() && !log->empty() && !is_own_stage)
			shards.push_back(layout.shard(stage, 0));
	}
	return shards;
}

}  // namespace protocol
