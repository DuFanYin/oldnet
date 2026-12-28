// A storage that keeps nothing and answers nothing. A test's storage overrides what the test looks at.
#pragma once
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
	void read_range(const protocol::ValueName &, uint64_t, size_t) override {}
	void write_range(const protocol::ValueName &, uint64_t, std::vector<char> &&) override {}
	void record_object_stored(const protocol::ValueName &) override {}
	void read_table_rows(const protocol::ValueName &, int, std::vector<int32_t> &&) override {}
	void append_log(
		const protocol::LogId &, const protocol::ValueName &, std::shared_ptr<const std::vector<char>>) override
	{
	}
	void read_log(const protocol::LogId &, const protocol::ValueName &, bool) override {}
	void drop_log(const protocol::LogId &) override {}
	void write_mark(const protocol::RequestMark &) override {}
	void wipe_and_restart() override {}
};

}  // namespace tests
