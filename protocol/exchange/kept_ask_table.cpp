#include "protocol/exchange/kept_ask_table.h"

#include <array>
#include <format>
#include <iterator>
#include <optional>

namespace protocol {

KeptAskTable::KeptAskTable(const Env &env, const Verifier &verify, const LocalValues &local_values,
	LocalPlace local_place, size_t max_count)
	: env_(env),
	  verify_(verify),
	  local_values_(local_values),
	  local_place_(local_place),
	  max_count_(max_count)
{
}

const KeptAsk *KeptAskTable::find(const ValueName &name, int32_t asker) const
{
	const auto by_asker = asks_.find(name);
	if (by_asker == asks_.end())
		return nullptr;
	const auto found = by_asker->second.find(asker);
	return found != by_asker->second.end() ? &found->second : nullptr;
}

bool KeptAskTable::add(const Ask &ask, int32_t asker, uint64_t at)
{
	const bool is_new = !find(ask.name, asker);
	if (is_new && count_ >= max_count_)
		return false;
	KeptAsk &kept_ask = asks_[ask.name][asker];
	if (is_new)
		count_++;
	if (kept_ask.last_asked_at != at)
		kept_ask.ranges.clear();
	kept_ask.ranges.push_back({ .offset = ask.offset, .length = ask.length });
	kept_ask.last_asked_at = at;
	kept_ask.priority = ask.priority;
	kept_ask.is_after_paired = ask.is_after_paired;
	earliest_asked_at_.add(at);
	return true;
}

void KeptAskTable::drop_ask(const ValueName &name, int32_t asker)
{
	const auto by_asker = asks_.find(name);
	if (by_asker == asks_.end() || by_asker->second.erase(asker) == 0)
		return;
	count_--;
	if (by_asker->second.empty())
		asks_.erase(by_asker);
}

// An ask becomes finished only when something it depends on changes, so most calls look only at the asks for the names
// in held_changed and for slices of them. All asks are looked at when what the local place will hold may have changed
// (LocalValues::WillHoldKey), when the request or a token arrived, or when the oldest ask may have expired.
std::vector<KeptAskTable::EndedAsk> KeptAskTable::take_ended(
	const std::vector<ValueName> &held_changed, const NodeRecord &node_record, uint64_t now)
{
	// Computed on its own: every call must update the key, whatever the other two conditions say.
	const bool will_hold_changed =
		will_hold_key_.update(local_values_.make_will_hold_key(local_place_, node_record));
	const bool has_new_header_value = std::any_of(held_changed.begin(), held_changed.end(), is_request_or_token);
	const bool may_have_expired = earliest_asked_at_.may_have_expired(now, env_.timing.kept_ask_expires_after());

	std::vector<EndedAsk> ended;
	if (will_hold_changed || has_new_header_value || may_have_expired) {
		for (auto entry = asks_.begin(); entry != asks_.end();)
			entry = take_ended_for(entry, node_record, now, ended);
		earliest_asked_at_.reset_to(earliest_asked_at());
		return ended;
	}
	for (const ValueName &name : asked_names(held_changed))
		take_ended_for(asks_.find(name), node_record, now, ended);
	verify_none_ended(node_record, now);
	return ended;
}

KeptAskTable::ByName::iterator KeptAskTable::take_ended_for(
	ByName::iterator entry, const NodeRecord &node_record, uint64_t now, std::vector<EndedAsk> &ended)
{
	auto &[name, by_asker] = *entry;
	const bool will_be_here = local_values_.will_hold(local_place_, node_record, name);
	std::array<std::optional<bool>, priority_count> is_here;  // by priority; each is looked up at most once
	for (auto ask_entry = by_asker.begin(); ask_entry != by_asker.end();) {
		auto &[asker, ask] = *ask_entry;
		std::optional<bool> &is_here_for_it = is_here[(size_t)ask.priority];
		if (!is_here_for_it)
			is_here_for_it = local_values_.find_bytes(local_place_, name, ask.priority) != nullptr;
		const Outcome outcome = outcome_of(ask, *is_here_for_it, will_be_here, now);
		if (outcome == Outcome::waiting) {
			++ask_entry;
			continue;
		}
		ended.push_back(
			EndedAsk{ .name = name, .asker = asker, .kept_ask = std::move(ask), .outcome = outcome });
		ask_entry = by_asker.erase(ask_entry);
		count_--;
	}
	return by_asker.empty() ? asks_.erase(entry) : std::next(entry);
}

KeptAskTable::Outcome KeptAskTable::outcome_of(const KeptAsk &ask, bool is_here, bool will_be_here, uint64_t now) const
{
	if (is_here)
		return Outcome::available;
	if (!will_be_here)
		return Outcome::unavailable;
	return now - ask.last_asked_at > env_.timing.kept_ask_expires_after() ? Outcome::expired : Outcome::waiting;
}

uint64_t KeptAskTable::earliest_asked_at() const
{
	uint64_t earliest = no_time;
	for (const auto &[name, by_asker] : asks_)
		for (const auto &[asker, ask] : by_asker)
			earliest = std::min(earliest, ask.last_asked_at);
	return earliest;
}

void KeptAskTable::verify_none_ended(const NodeRecord &node_record, uint64_t now) const
{
	const ValueName *ended = nullptr;
	verify_.check([&] {
		for (const auto &[name, by_asker] : asks_) {
			const bool will_be_here = local_values_.will_hold(local_place_, node_record, name);
			for (const auto &[asker, ask] : by_asker) {
				const bool is_here =
					local_values_.find_bytes(local_place_, name, ask.priority) != nullptr;
				if (outcome_of(ask, is_here, will_be_here, now) != Outcome::waiting)
					ended = &name;
			}
		}
		return !ended;
	}, [&] {
		return std::format(
			"the kept ask for {} is finished, though nothing it depends on changed", ended->str());
	});
}

std::set<ValueName> KeptAskTable::asked_names(const std::vector<ValueName> &names) const
{
	std::set<ValueName> asked;
	if (asks_.empty())
		return asked;
	for (const ValueName &name : names) {
		if (asks_.count(name))
			asked.insert(name);
		if (can_be_sliced(name))
			add_asked_slices(name, asked);
	}
	return asked;
}

// Names are ordered by stage or shard and then by slice, before anything else. So the loop finds the slices of `whole`
// by jumping from one slice number to the next.
void KeptAskTable::add_asked_slices(const ValueName &whole, std::set<ValueName> &asked) const
{
	auto entry = asks_.lower_bound(slice_name(whole, 0));
	while (entry != asks_.end() && entry->first.stage_or_shard == whole.stage_or_shard && entry->first.is_slice()) {
		const ValueName &name = entry->first;
		const ValueName slice = slice_name(whole, name.slice);
		if (name == slice)
			asked.insert(slice);
		entry = asks_.lower_bound(name < slice ? slice : slice_name(whole, slice.slice + 1));
	}
}

std::vector<ValueName> KeptAskTable::drop_step_asks(int32_t asker, const RequestId &request)
{
	std::vector<ValueName> names;
	for (const auto &[name, by_asker] : asks_)
		if (name.request == request && !is_request_or_token(name) && by_asker.contains(asker))
			names.push_back(name);
	for (const ValueName &name : names)
		drop_ask(name, asker);
	return names;
}

std::vector<std::pair<int32_t, ValueName>> KeptAskTable::clear()
{
	std::vector<std::pair<int32_t, ValueName>> dropped;
	for (const auto &[name, by_asker] : asks_)
		for (const auto &[asker, ask] : by_asker)
			dropped.emplace_back(asker, name);
	asks_.clear();
	count_ = 0;
	earliest_asked_at_ = {};
	will_hold_key_ = {};
	return dropped;
}

}  // namespace protocol
