#include "simulator/cluster/moments.h"

#include <array>
#include <format>

using namespace protocol;

namespace simulator {

namespace {

struct DecisionName {
	const char *name;
	bool has_before;  // it can be seen from outside before it is made
};
constexpr std::array<DecisionName, 6> decisions = { {
	// by Decision
	{ "begin", true },
	{ "evict", false },
	{ "replay", false },
	{ "leave", false },
	{ "done", true },
	{ "token", false },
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
	for (size_t i = 0; i < decisions.size(); i++)
		if (decision == decisions[i].name && (is_after || (is_before && decisions[i].has_before)))
			return DecisionPoint{ .decision = (Decision)i, .is_made = is_after };
	return std::nullopt;
}

std::string Moment::str() const
{
	return std::format("{}-{}: node {}, shard {}, needs shard {}", is_made ? "after" : "before",
		decisions[(size_t)decision].name, node, shard, needed_shard);
}

void Moments::comes(const Moment &moment)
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

void Moments::record_tokens(size_t before, size_t now, size_t all)
{
	for (size_t i = before; i < now; i++)
		comes({ .decision = Decision::token });
	if (all > 0 && before < all - 1 && now >= all - 1)
		comes({ .decision = Decision::done, .is_made = false });
	if (before < all && now >= all)
		comes({ .decision = Decision::done });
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
		comes({ .decision = Decision::begin, .node = node });

	const bool is_first_to_put_off = is_put_off && put_off_.emplace(before.request, now.request).second;
	if (is_first_to_put_off)
		comes({ .decision = Decision::put_off, .node = node });

	const bool has_a_kv_cache_now =
		now.lane_record.kv_cache_step != no_step && before.lane_record.kv_cache_step == no_step;
	const bool is_logged_further = now.lane_record.log_progress.shared_through > now.lane_record.kv_cache_step;
	if (has_a_kv_cache_now && is_logged_further)
		comes({ .decision = Decision::replay, .node = node, .shard = now.shard, .needed_shard = now.shard });

	// The moment belongs to the shard that the node left.
	if (now.shard != before.shard)
		comes({ .decision = Decision::leave, .node = node, .shard = before.shard, .needed_shard = now.shard });
}

}  // namespace simulator
