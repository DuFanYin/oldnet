// Request marks: what a node's storage keeps of the requests besides their logs. The node writes a mark each time what
// it says of a requester changes. Marks outlive the logs, so the node remembers for good that a request ended (spec:
// RequestQueue).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

struct RequestMark {
	RequestId request;  // the requester's latest; its earlier ones have ended
	// first_token_step: the step that yields the first token. n_gen: how many tokens to generate (0: the node does
	// not hold the request itself).
	int32_t first_token_step = 0, n_gen = 0;
	bool has_request() const { return n_gen > 0; }  // the request itself is here
	bool operator==(const RequestMark &) const = default;
};

inline constexpr size_t request_mark_bytes = 20;

// The marks in a storage's file, one per line. Only the last mark of each requester counts. The file is compacted,
// rewritten with those alone, once it has at least min_lines lines and twice as many as requesters. So its length
// follows the number of requesters, not of requests.
class RequestMarks {
public:
	static constexpr size_t min_lines = 64;
	// Whether the next put compacts the file.
	bool should_compact() const { return lines_ >= std::max(min_lines, 2 * latest_.size()); }
	// How many lines the next put writes.
	size_t lines_to_write(const RequestMark &mark) const
	{
		if (!should_compact())
			return 1;
		const bool is_new_requester = !latest_.count(mark.request.requester);
		return latest_.size() + is_new_requester;
	}
	void put(const RequestMark &mark)
	{
		const size_t lines = lines_to_write(mark);
		lines_ = should_compact() ? lines : lines_ + lines;
		latest_[mark.request.requester] = mark;
	}
	void restore(const RequestMark &mark)  // a line of the file, read back at startup
	{
		latest_[mark.request.requester] = mark;
		lines_++;
	}
	std::vector<RequestMark> latest_marks() const
	{
		std::vector<RequestMark> marks;
		for (const auto &[requester, mark] : latest_)
			marks.push_back(mark);
		return marks;
	}
	size_t lines() const { return lines_; }

private:
	std::map<int32_t, RequestMark> latest_;  // by requester
	size_t lines_ = 0;                       // in the file
};

}  // namespace protocol
