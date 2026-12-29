#include "protocol/base/names.h"

#include <format>

namespace protocol {

std::string RequestId::str() const { return *this ? std::format("{}/{}", requester, number) : "none"; }

std::string ValueName::str() const
{
	const std::string slice_suffix = is_slice() ? std::format("/{}", slice) : "";
	switch (kind) {
	case ValueKind::request:
		return "request";
	case ValueKind::token:
		return std::format("Y({})", step);
	case ValueKind::stage_output:
		return std::format("H({},{})", stage_or_shard, step);
	case ValueKind::partial_sum:
		return std::format(
			"A({},{},{}){}", stage_or_shard, static_cast<int>(allreduce_number), step, slice_suffix);
	case ValueKind::sum:
		return std::format(
			"S({},{},{}){}", stage_or_shard, static_cast<int>(allreduce_number), step, slice_suffix);
	case ValueKind::weights:
		return std::format("W({},{})", stage_or_shard, step);
	case ValueKind::table_rows:
		return std::format("R({},{})", stage_or_shard, step);
	case ValueKind::tables:
		return std::format("T({},{})", stage_or_shard, step);
	case ValueKind::snapshot:
		return std::format("K({},{},{})", stage_or_shard, step, static_cast<int>(allreduce_number));
	}
	return "?";
}

}  // namespace protocol
