#include "simulator/oracle/recovery_part.h"

#include <format>
#include <utility>

using namespace protocol;

namespace simulator {

namespace {

struct PartInfo {
	const char *name;
	const char *description;  // what its node or request did; for a core: during what
	double max_ratio;
};

constexpr double max_step_ratio = 1.4;  // of the step after a catch-up, and of steps in a row

// By RecoveryPart. No formula gives max_ratio: each is some way above the largest ratio of the small runs with nothing
// wrong (tests/sim_small.sh). For pulled, refilled and steps in a row that way is a fifth, taken by hand: the largest
// were 1.43, 1.67 and 1.19. For caught-up it was 1.61, and 1.79 in longer runs, where a slow storage reads the table
// rows of a step behind the logged values of a later one.
constexpr PartInfo part_infos[] = {
	{ .name = "replaced", .description = "was sent there", .max_ratio = 1.25 },
	{ .name = "pulled", .description = "pulled its weights", .max_ratio = 1.7 },
	{ .name = "loaded", .description = "loaded them", .max_ratio = 2.1 },
	{ .name = "caught-up", .description = "caught up last", .max_ratio = 2 },
	{ .name = "resumed", .description = "went a step on", .max_ratio = max_step_ratio },
	{ .name = "prompt", .description = "read its prompt", .max_ratio = max_step_ratio },
	{ .name = "steady", .description = "went on", .max_ratio = max_step_ratio },
	// The rules only bound it by as many times as nodes are taken from at once, which is looser.
	{ .name = "refilled", .description = "took its storage's shards in again", .max_ratio = 2 },
	{ .name = "core-steady",
		.description = "in which a request went on, the pieces of a prompt's further tokens left out",
		.max_ratio = 0.15 },
	{ .name = "core-recovery", .description = "in which one recovered", .max_ratio = 0.53 },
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
	if (measured.part == RecoveryPart::core_steady || measured.part == RecoveryPart::core_recovery)
		return std::format("{}had its core at the protocol's and its kernel's work {:.1f}% of {:.0f} s {}, "
				   "{:.0f}% at the most ({})",
			who, 100 * measured.ratio_to_expected(), measured.expected_s, info.description,
			100 * info.max_ratio, info.name);
	const std::string request = measured.request ? std::format("request {}: ", measured.request) : "";
	return std::format("at {:.3f} {}{}{} in {:.1f} s, to take {:.1f} s: {:.2f} times, {:.2f} at the most ({})",
		measured.ended_at_s, request, who, info.description, measured.took_s, measured.expected_s,
		measured.ratio_to_expected(), info.max_ratio, info.name);
}

}  // namespace simulator
