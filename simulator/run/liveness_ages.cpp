#include "simulator/run/liveness_ages.h"

#include <algorithm>
#include <print>
#include <vector>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/time.h"

using namespace protocol;

namespace simulator {

static constexpr Duration sample_interval = Duration::from_ns(100'000'000);

namespace {

// Pairs by age. The last bucket takes all older ages.
struct Histogram {
	static constexpr Duration bucket = Duration::from_ns(25'000'000);
	std::vector<size_t> pairs = std::vector<size_t>(1024);
	size_t all = 0;

	void add(Duration age)
	{
		pairs[std::min<size_t>(age.ns() / bucket.ns(), pairs.size() - 1)]++;
		all++;
	}
	// The upper end of the highest bucket such that at least one pair in `count` is in it or in a higher one.
	Duration age_reached_by_one_in(size_t count) const
	{
		size_t past = 0;
		for (size_t index = pairs.size(); index-- > 0;) {
			past += pairs[index];
			if (past * count >= all)
				return (index + 1) * bucket;
		}
		return {};
	}
};

}  // namespace

void LivenessAges::Ages::keep_max(const Ages &other)
{
	oldest = std::max(oldest, other.oldest);
	median = std::max(median, other.median);
	reached_by_one_in_thousand = std::max(reached_by_one_in_thousand, other.reached_by_one_in_thousand);
	misjudgements = std::max(misjudgements, other.misjudgements);
	unnoticed_failures = std::max(unnoticed_failures, other.unnoticed_failures);
}

LivenessAges::Ages LivenessAges::ages_now(const SimulatedCluster &cluster)
{
	const int nodes = cluster.env.layout.N;
	IndexedVector<char> runs;  // by node
	for (int node = 0; node < nodes; node++)
		runs.push_back(cluster.is_running(node) && !cluster.network.is_cut_off(node));
	Ages ages;
	Histogram histogram;
	for (int node = 0; node < nodes; node++) {
		if (!runs[node])
			continue;
		const SimulatedDevice &device = cluster.nodes[node].device;
		const Liveness &liveness = device.node->membership().liveness();
		const Time born = device.node->membership().peer_records().started_at();
		const Time clock = device.local_time();
		for (int other = 0; other < nodes; other++) {
			if (other == node)
				continue;
			const bool is_judged_failed = liveness.is_failed(other, clock);
			if (!runs[other]) {
				ages.unnoticed_failures += !is_judged_failed;
				continue;
			}
			ages.misjudgements += is_judged_failed;
			const Time known_alive =
				std::max({ liveness.last_known_alive(other), born, liveness.connected_since() });
			const Duration age = clock - std::min(clock, known_alive);
			ages.oldest = std::max(ages.oldest, age);
			histogram.add(age);
		}
	}
	ages.reached_by_one_in_thousand = histogram.age_reached_by_one_in(1000);
	ages.median = histogram.age_reached_by_one_in(2);
	return ages;
}

void LivenessAges::sample(const SimulatedCluster &cluster)
{
	const Time now = cluster.env.queue.now;
	if (now < next_sample_at_)
		return;
	next_sample_at_ = now + sample_interval;
	samples_[now.ns() / common::s_to_ns(1)].keep_max(ages_now(cluster));
}

void LivenessAges::print() const
{
	for (const auto &[second, ages] : samples_)
		std::println(
			"liveness-ages: second {}: the oldest {:.3f} s, one in a thousand past {:.3f}, the median {:.3f}; {} pairs mistaken, {} not noticed yet",
			second, common::ns_to_s(ages.oldest.ns()),
			common::ns_to_s(ages.reached_by_one_in_thousand.ns()), common::ns_to_s(ages.median.ns()),
			ages.misjudgements, ages.unnoticed_failures);
}

}  // namespace simulator
