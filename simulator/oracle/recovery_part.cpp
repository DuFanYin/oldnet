#include "simulator/oracle/recovery_part.h"

#include <format>
#include <utility>

using namespace protocol;

namespace simulator {

namespace {

struct PartInfo {
	const char *name;
	const char *description;  // what its node or request did
	double max_ratio;
};

// Replaced is due at a bound, so it may take no longer. The others are due an average, and no formula says how far
// beyond it a run may go. Each limit is above the largest ratio of tests/sim_small.sh and of some 600 other runs with
// up to 1,200 steps, all with nothing wrong. What was not due there is work or waiting of the protocol's own:
// - copies and logs, 1.40: where links lose a twentieth, pieces are asked for again that are still on their way. The
//   largest met an outage as well, which besides_s allows.
// - steps, 1.36 but for what besides_s allows: a value lost whole is asked for again up to a second later.
// - cores, 1.48: a large value that is not made yet is asked of one node after another, and then each sends a part.
// Of 928 more runs seven are reported. In four, half of the pieces that came to a core were of no use, as above. In
// two, the last range of an extra copy was asked of a node that loaded weights, and waited for its storage until it
// had. In one, a stage made steps again whose logs only a node of another stage had.
constexpr double max_transfer_ratio = 1.5;
constexpr double max_step_ratio = 1.4;
constexpr double max_core_ratio = 1.5;

// By RecoveryPart.
constexpr PartInfo part_infos[] = {
	{ .name = "replaced", .description = "was sent there", .max_ratio = 1 },
	{ .name = "pulled", .description = "pulled its weights", .max_ratio = max_transfer_ratio },
	{ .name = "loaded", .description = "loaded them", .max_ratio = max_transfer_ratio },
	{ .name = "caught-up", .description = "caught up last", .max_ratio = max_transfer_ratio },
	{ .name = "resumed", .description = "went a step on", .max_ratio = max_step_ratio },
	{ .name = "prompt", .description = "read its prompt", .max_ratio = max_step_ratio },
	{ .name = "steady", .description = "went on", .max_ratio = max_step_ratio },
	{ .name = "refilled", .description = "took its storage's shards in again", .max_ratio = max_transfer_ratio },
	{ .name = "core-steady",
		.description = "had its core at work as a request went on",
		.max_ratio = max_core_ratio },
	{ .name = "core-recovery",
		.description = "had its core at work as one recovered",
		.max_ratio = max_core_ratio },
};

const PartInfo &info_of(RecoveryPart part) { return part_infos[std::to_underlying(part)]; }

}  // namespace

const char *name_of(RecoveryPart part) { return info_of(part).name; }

double max_ratio_of(RecoveryPart part) { return info_of(part).max_ratio; }

std::string describe(const MeasuredPart &measured)
{
	const PartInfo &info = info_of(measured.part);
	std::string who;
	if (measured.node != no_node)
		who = measured.shard == no_shard ? std::format("node {}, on no shard, ", measured.node)
						 : std::format("node {}, on shard {}, ", measured.node, measured.shard);
	const std::string request = measured.request ? std::format("request {}: ", measured.request) : "";
	const std::string besides = measured.besides_s > 0 ? std::format(" and {:.1f} s", measured.besides_s) : "";
	return std::format("at {:.3f} {}{}{} in {:.1f} s, to take {:.1f} s: {:.2f} times, {:.2f}{} at the most ({})",
		measured.ended_at_s, request, who, info.description, measured.took_s, measured.expected_s,
		measured.ratio_to_expected(), info.max_ratio, besides, info.name);
}

}  // namespace simulator
