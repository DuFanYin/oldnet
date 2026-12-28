#include "simulator/run/liveness_ages.h"

#include <algorithm>
#include <print>
#include <vector>

using namespace protocol;

namespace simulator {

static constexpr uint64_t sample_interval_ns = 100000000;

namespace {

// How many pairs there are of each age, in buckets of 25 ms. The last bucket takes all older ages.
struct Histogram {
	static constexpr uint64_t bucket_ns = 25000000;
	std::vector<size_t> pairs = std::vector<size_t>(1024);
	size_t all = 0;

	void add(uint64_t age)
	{
		pairs[std::min<size_t>(age / bucket_ns, pairs.size() - 1)]++;
		all++;
	}
	// The upper end of the highest bucket such that at least one pair in `count` is in it or in a higher one.
	uint64_t age_reached_by_one_in(size_t count) const
	{
		size_t past = 0;
		for (size_t bucket = pairs.size(); bucket-- > 0;) {
			past += pairs[bucket];
			if (past * count >= all)
				return (bucket + 1) * bucket_ns;
		}
		return 0;
	}
};

}  // namespace

void LivenessAges::Ages::keep_max(const Ages &other)
{
	oldest = std::max(oldest, other.oldest);
	median = std::max(median, other.median);
	reached_by_one_in_thousand = std::max(reached_by_one_in_thousand, other.reached_by_one_in_thousand);
	false_failures = std::max(false_failures, other.false_failures);
	unnoticed_failures = std::max(unnoticed_failures, other.unnoticed_failures);
}

LivenessAges::Ages LivenessAges::ages_now(const SimulatedCluster &cluster)
{
	const int nodes = cluster.env.layout.N;
	std::vector<char> runs;  // by node
	for (int node = 0; node < nodes; node++)
		runs.push_back(cluster.is_running(node) && !cluster.network.is_cut_off(node));
	Ages ages;
	Histogram histogram;
	for (int node = 0; node < nodes; node++) {
		if (!runs[(size_t)node])
			continue;
		const SimulatedDevice &device = cluster.nodes[(size_t)node].device;
		const Liveness &liveness = device.node->membership().liveness;
		const uint64_t born = device.node->membership().peer_records.started_at;
		const uint64_t clock = device.local_time();
		for (int other = 0; other < nodes; other++) {
			if (other == node)
				continue;
			const bool is_judged_failed = liveness.is_failed(other, clock);
			if (!runs[(size_t)other]) {
				ages.unnoticed_failures += !is_judged_failed;
				continue;
			}
			ages.false_failures += is_judged_failed;
			const uint64_t known_alive =
				std::max({ liveness.last_known_alive(other), born, liveness.connected_since });
			const uint64_t age = clock - std::min(clock, known_alive);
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
	const uint64_t now = cluster.env.queue.now;
	if (now < next_sample_at_)
		return;
	next_sample_at_ = now + sample_interval_ns;
	samples_[now / 1000000000].keep_max(ages_now(cluster));
}

void LivenessAges::print() const
{
	for (const auto &[second, ages] : samples_)
		std::println(
			"liveness-ages: second {}: the oldest {:.3f} s, one in a thousand past {:.3f}, the median {:.3f}; {} pairs mistaken, {} not noticed yet",
			second, ages.oldest / 1e9, ages.reached_by_one_in_thousand / 1e9, ages.median / 1e9,
			ages.false_failures, ages.unnoticed_failures);
}

}  // namespace simulator
