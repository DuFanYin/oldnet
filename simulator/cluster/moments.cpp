#include "simulator/cluster/moments.h"

#include <array>
#include <format>
#include <utility>

using namespace protocol;

namespace simulator {

namespace {

struct DecisionName {
	Decision decision;
	const char *name;
	bool has_before;  // it can be seen before it is made
};
constexpr std::array<DecisionName, 6> decisions = { {
	// by Decision
	{ Decision::begin, "begin", true },
	{ Decision::put_off, "evict", false },
	{ Decision::replay, "replay", false },
	{ Decision::leave, "leave", false },
	{ Decision::done, "done", true },
	{ Decision::token, "token", false },
} };

}  // namespace

std::optional<DecisionPoint> Moment::parse_moment_name(const std::string &name)
{
	const size_t dash = name.find('-');
	if (dash == std::string::npos)
		return std::nullopt;
	const std::string when = name.substr(0, dash);
	const std::string decision = name.substr(dash + 1);
	const bool is_after = when == "after";
	const bool is_before = when == "before";
	for (const DecisionName &known : decisions) {
		const bool can_be_seen = is_after || (is_before && known.has_before);
		if (can_be_seen && decision == known.name)
			return DecisionPoint{ .decision = known.decision, .is_made = is_after };
	}
	return std::nullopt;
}

std::string Moment::str() const
{
	return std::format("{}-{}: node {}, shard {}, needs shard {}", is_made ? "after" : "before",
		decisions[std::to_underlying(decision)].name, node, shard, shard_to_read);
}

void Moments::record_moment(const Moment &moment)
{
	const DecisionPoint point{ .decision = moment.decision, .is_made = moment.is_made };
	const int nth = ++count_[point];
	if (on_every_moment)
		on_every_moment(moment);
	const auto [first, last] = waiting_.equal_range(Key{ .point = point, .nth = nth });
	for (auto it = first; it != last; ++it)
		it->second(moment);
	waiting_.erase(first, last);
}

void Moments::record_tokens(int count_before, int count_now, int asked_count)
{
	for (int i = count_before; i < count_now; i++)
		record_moment({ .decision = Decision::token });
	if (asked_count > 0 && count_before < asked_count - 1 && count_now >= asked_count - 1)
		record_moment({ .decision = Decision::done, .is_made = false });
	if (count_before < asked_count && count_now >= asked_count)
		record_moment({ .decision = Decision::done });
}

int Moments::count_of(Decision decision) const
{
	const auto found = count_.find({ .decision = decision, .is_made = true });
	return found != count_.end() ? found->second : 0;
}

void Moments::record_node_change(int node, const NodeState &before, const NodeState &now, bool is_put_off)
{
	const bool is_first_to_compute = now.request && begun_.insert(now.request).second;
	if (is_first_to_compute)
		record_moment({ .decision = Decision::begin, .node = node });

	const bool is_first_to_put_off = is_put_off && put_off_.emplace(before.request, now.request).second;
	if (is_first_to_put_off)
		record_moment({ .decision = Decision::put_off, .node = node });

	const bool has_a_kv_cache_now =
		now.lane_record.kv_cache_step != no_step && before.lane_record.kv_cache_step == no_step;
	const bool is_logged_further = now.lane_record.log_progress.shared_through > now.lane_record.kv_cache_step;
	if (has_a_kv_cache_now && is_logged_further)
		record_moment(
			{ .decision = Decision::replay, .node = node, .shard = now.shard, .shard_to_read = now.shard });

	if (now.shard != before.shard)
		record_moment({ .decision = Decision::leave,
			.node = node,
			.shard = before.shard,
			.shard_to_read = now.shard });
}

}  // namespace simulator
