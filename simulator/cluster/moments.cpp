#include "simulator/cluster/moments.h"

#include <algorithm>
#include <array>
#include <format>

using namespace protocol;

namespace simulator {

namespace {

struct Named {
	const char *name;
	bool before;	// it has a before that can be seen
};
constexpr std::array<Named, 13> names = { { { "admit", true },
					    { "evict", false },
					    { "recompute", true },
					    { "stuck", false },
					    { "follow", false },
					    { "watermark", false },
					    { "checkpoint", true },
					    { "drop", false },
					    { "leave", true },
					    { "take-over", true },
					    { "step-down", false },
					    { "done", true },
					    { "token", false } } };

}	// namespace

std::optional<std::pair<Decision, bool>> Moment::named(const std::string &name)
{
	const size_t dash = name.find('-');
	const std::string when = name.substr(0, dash), of = dash == std::string::npos ? "" : name.substr(dash + 1);
	for (size_t i = 0; i < names.size(); i++)
		if (of == names[i].name && (when == "after" || (when == "before" && names[i].before)))
			return std::pair{ (Decision)i, when == "after" };
	return std::nullopt;
}

std::string Moment::str() const
{
	return std::format("{}-{}: node {}, shard {}, needs shard {}", made ? "after" : "before", names[(size_t)of].name, node, shard, needs);
}

void Moments::comes(const Moment &m)
{
	const int k = ++count[{ m.of, m.made }];
	if (each)
		each(m);
	const auto [first, last] = waiting.equal_range(Key{ m.of, m.made, k });
	for (auto it = first; it != last; ++it)
		it->second(m);
	waiting.erase(first, last);
}

void Moments::tokens(size_t before, size_t now, size_t all)
{
	for (size_t i = before; i < now; i++)
		comes({ Decision::token });
	if (all > 0 && before < all - 1 && now >= all - 1)
		comes({ Decision::done, false });
	if (before < all && now >= all)
		comes({ Decision::done });
}

void Moments::node(int n, const NodeSays &before, const NodeSays &now)
{
	const int q = before.self.shard;	// where it was as it decided
	bool gone = now.self.shard != before.self.shard;
	furthest.resize(std::max(furthest.size(), now.told.size()));
	for (size_t l = 0; l < now.told.size(); l++) {
		Told &far = furthest[l];
		const Told &t = now.told[l], &t0 = before.told[l];
		const LaneRecord &r = now.rec[l], &r0 = before.rec[l];
		if (t.admission > far.admission) {
			if (far.live())
				comes({ Decision::evict, true, n });
			comes({ Decision::admit, true, n });
			far = Told{};
			far.admission = t.admission;
		}
		if (t.admission == far.admission) {
			if (t.completing > std::max(far.completing, far.completed))
				comes({ Decision::checkpoint, false, n });
			if (t.completed > far.completed)
				comes({ Decision::checkpoint, true, n });
			else if (t.admission == t0.admission && t.completed > t0.completed)
				comes({ Decision::drop, true, n, q, q });
			if (t.attempt.number > far.attempt.number)
				comes({ Decision::recompute, true, n, stuck_on, stuck_on });
			else if (t.attempt == far.attempt && t.watermark > far.watermark)
				comes({ Decision::watermark, true, n });
			far.join(t);
		}
		if (now.asking_since[l] != 0 && before.asking_since[l] == 0)
			comes({ Decision::recompute, false, n, stuck_on, stuck_on });
		if (t.admission != t0.admission)
			continue;
		if (r.attempt.number > r0.attempt.number)
			comes({ Decision::follow, true, n, q, q });
		if (r.stuck && !r0.stuck) {
			stuck_on = now.self.shard;
			comes({ Decision::stuck, true, n, stuck_on, stuck_on });
		}
		// (it holds the role, and lets go of the KV cache it had of its shard)
		gone = gone || (now.self.role && r.attempt == r0.attempt && r0.cache != NONE && r.cache == NONE && !t.done);
	}
	// told to go: wished onto another shard. A node that may leave goes as it is told, in the same input
	if (!before.leaving && !now.self.role && (now.leaving || now.self.shard != before.self.shard))
		comes({ Decision::leave, false, n, q, q });
	if (gone)
		comes({ Decision::leave, true, n, q, now.self.role ? q : now.self.shard });	// (under the role it is on none)
	if (now.self.coordinator < 0 && before.self.coordinator >= 0)
		comes({ Decision::take_over, false, n, q, q });
	if (now.self.role != before.self.role)
		comes({ now.self.role ? Decision::take_over : Decision::step_down, true, n, q, q });
}

}	// namespace simulator
