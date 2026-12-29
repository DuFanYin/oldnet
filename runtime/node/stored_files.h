// The names of the files that a storage keeps of the requests (disk_storage.h), written and read back here.
#pragma once
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

#include "common/parse_number.h"
#include "protocol/base/names.h"
#include "protocol/io/storage.h"

namespace runtime {

// What follows a file's name while the file is not whole: written anew, fetched from other nodes, or saved.
inline constexpr const char *replacing_suffix = ".tmp", *fetched_suffix = ".part", *saving_suffix = ".saving";

// Reads the numbers of "a_b_.." into `numbers`. False if the name is not these alone.
template <std::integral... Numbers> bool read_file_name(std::string_view name, Numbers &...numbers)
{
	size_t left = sizeof...(numbers);
	const auto read = [&](auto &number) {
		const size_t end = --left ? name.find('_') : name.size();
		if (end == name.npos)
			return false;
		const auto parsed =
			common::parse_number<std::remove_reference_t<decltype(number)>>(name.substr(0, end));
		name.remove_prefix(left ? end + 1 : end);
		number = parsed.value_or(0);
		return parsed.has_value();
	};
	return (read(numbers) && ...);
}

inline std::string log_file_name(const protocol::LogId &log)
{
	return std::format("{}_{}_{}", log.request.requester, log.request.number, log.stage);
}
inline std::optional<protocol::LogId> log_of_file(std::string_view name)
{
	protocol::LogId log;
	return read_file_name(name, log.request.requester, log.request.number, log.stage) ? std::optional(log)
											  : std::nullopt;
}

// Of any range of the snapshot.
inline std::string snapshot_file_name(const protocol::ValueName &snapshot)
{
	return std::format("{}_{}_{}_{}", snapshot.request.requester, snapshot.request.number, snapshot.stage_or_shard,
		snapshot.step);
}
inline std::optional<protocol::ValueName> snapshot_of_file(std::string_view name)
{
	protocol::RequestId request;
	int32_t shard = 0, step = 0;
	return read_file_name(name, request.requester, request.number, shard, step)
		? std::optional(protocol::snapshot_name(request, shard, step, 0))
		: std::nullopt;
}

}  // namespace runtime
