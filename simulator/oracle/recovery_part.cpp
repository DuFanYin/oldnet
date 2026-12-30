#include "simulator/oracle/recovery_part.h"

#include <format>
#include <utility>

using namespace protocol;

namespace simulator {

namespace {

struct PartInfo {
	const char *name;
	const char *description;  // what its node or request did
	bool is_due_at_bound = false;
};

// By RecoveryPart.
constexpr PartInfo part_infos[] = {
	{ .name = "replaced", .description = "was sent there", .is_due_at_bound = true },
	{ .name = "pulled", .description = "pulled its weights" },
	{ .name = "loaded", .description = "loaded them" },
	{ .name = "caught-up", .description = "caught up last" },
	{ .name = "resumed", .description = "went a step on" },
	{ .name = "prompt", .description = "read its prompt" },
	{ .name = "steady", .description = "went on" },
	{ .name = "refilled", .description = "took its storage's shards in again" },
	{ .name = "core-steady", .description = "had its core at work as a request went on" },
	{ .name = "core-steady-share",
		.description = "had its core at work as a request went on, the pieces of a prompt's further tokens "
			       "left out,",
		.is_due_at_bound = true },
	{ .name = "core-recovery", .description = "had its core at work as one recovered" },
};

const PartInfo &info_of(RecoveryPart part) { return part_infos[std::to_underlying(part)]; }

}  // namespace

const char *name_of(RecoveryPart part) { return info_of(part).name; }

bool is_due_at_bound(RecoveryPart part) { return info_of(part).is_due_at_bound; }

std::string describe(const MeasuredPart &measured)
{
	const PartInfo &info = info_of(measured.part);
	std::string who;
	if (measured.node != no_node)
		who = measured.shard == no_shard ? std::format("node {}, on no shard, ", measured.node)
						 : std::format("node {}, on shard {}, ", measured.node, measured.shard);
	const std::string request = measured.request ? std::format("request {}: ", measured.request) : "";
	const std::string besides =
		measured.besides_s > 0 ? std::format(" and {:.1f} s besides", measured.besides_s) : "";
	return std::format("at {:.3f} {}{}{} in {:.1f} s, to take {:.1f} s{}: {:.2f} times{} ({}){}",
		measured.ended_at_s, request, who, info.description, measured.took_s, measured.expected_s, besides,
		measured.ratio_to_expected(), info.is_due_at_bound ? " its bound" : "", info.name,
		measured.is_under_way ? ", and is not over" : "");
}

}  // namespace simulator
