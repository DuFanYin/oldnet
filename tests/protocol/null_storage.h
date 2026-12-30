// A storage that keeps nothing and answers nothing. A test's storage overrides what the test looks at.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "protocol/io/storage.h"

namespace tests {

struct NullStorage : protocol::NodeStorage {
	std::vector<protocol::StoredLog> stored_logs() const override { return {}; }
	std::vector<protocol::RequestMark> stored_marks() const override { return {}; }
	void raise_incarnation(uint32_t) override {}
	void read_range(const protocol::ValueName &, uint64_t, size_t, protocol::Priority) override {}
	void write_range(
		const protocol::ValueName &, uint64_t, std::vector<char> &&, uint64_t, protocol::Priority) override
	{
	}
	void record_object_stored(const protocol::ValueName &) override {}
	void read_table_rows(const protocol::ValueName &, int, std::vector<int32_t> &&, protocol::Priority) override {}
	std::vector<protocol::StoredSnapshot> stored_snapshots() const override { return {}; }
	void drop_object(const protocol::ValueName &) override {}
	void drop_written_ranges(const protocol::ValueName &) override {}
	void append_log(const protocol::LogId &, const protocol::ValueName &, protocol::SharedBytes,
		protocol::Priority) override
	{
	}
	void read_log(const protocol::LogId &, const protocol::ValueName &, protocol::Priority) override {}
	void drop_log(const protocol::LogId &) override {}
	void write_mark(const protocol::RequestMark &) override {}
	void wipe_and_restart() override {}
};

// The storage's answer to the last of these writes that is of the range. If there is none, it is of no pull.
inline protocol::RangeWritten last_written(
	const std::vector<protocol::RangeWritten> &writes, const protocol::ValueName &range)
{
	const auto write = std::ranges::find(writes.rbegin(), writes.rend(), range, &protocol::RangeWritten::range);
	return write != writes.rend() ? *write : protocol::RangeWritten(range);
}

}  // namespace tests
