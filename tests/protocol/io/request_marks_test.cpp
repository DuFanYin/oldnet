// Tests of the request marks (protocol/io/request_marks.h).
#include <algorithm>
#include <cstdint>
#include <format>

#include "protocol/io/request_marks.h"
#include "tests/check.h"

using namespace protocol;

// The lines are counted here as a storage writes them.
TEST(request_marks_file_grows_with_the_requesters_and_not_with_the_requests)
{
	for (const size_t requester_count : std::initializer_list<size_t>{ 1, 200 }) {
		const size_t max_lines = std::max(RequestMarks::min_lines, 2 * requester_count);
		RequestMarks marks;
		size_t lines = 0;
		for (uint32_t number = 1; number <= 100; number++)
			for (int32_t requester = 0; requester < static_cast<int32_t>(requester_count); requester++) {
				const RequestMark mark{ .request = { requester, number } };
				const size_t written_lines = marks.lines_to_write(mark);
				lines = marks.should_compact() ? written_lines : lines + written_lines;
				marks.put(mark);
				CHECK(lines <= max_lines, std::format("{} lines", lines));
			}
		CHECK(marks.latest_marks().size() == requester_count);
	}
}
