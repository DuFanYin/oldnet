// What a node's storage keeps of the requests besides their logs: a mark for each change of what the node says of one,
// a line each, in the order put. A mark outlives the request's log: that a request ended is remembered of every
// requester for good (spec/2-decisions/queue: "What a node remembers of what ended").
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

struct RequestMark {
	RequestId request;	// (none: a mark of top alone)
	uint32_t epoch = 0;	// its admission's
	bool ended = false;	// it ended, and its requester's before it
	uint32_t top = 0;	// the greatest epoch the node had seen, of any admission, as this was put
	int32_t first = 0, n_gen = 0;	// (not ended) the step that gives its first token, and how many it is to have
	bool operator==(const RequestMark &) const = default;
};

inline constexpr size_t request_mark_bytes = 32;	// one, in the storage

// The marks in a storage: of each requester the last put is the one that counts. The file they are in is written again
// with those alone once it holds twice as many lines as requesters (fewest at least): it is as long as the requesters
// are many, however many requests come. The last mark put has the greatest top, so none is lost with a line let go of
class RequestMarks {
public:
	static constexpr size_t fewest = 64;
	bool again() const { return lines_ >= std::max(fewest, 2 * last_.size()); }	// the next is put with the file written again
	size_t next_lines(const RequestMark &m) const { return again() ? last_.size() + !last_.count(m.request.requester) : 1; }	// ... and so many
	void put(const RequestMark &m)
	{
		const size_t lines = next_lines(m);
		lines_ = again() ? lines : lines_ + lines;
		last_[m.request.requester] = m;
	}
	void found(const RequestMark &m)	// a line of the file, as it is read through
	{
		last_[m.request.requester] = m;
		lines_++;
	}
	std::vector<RequestMark> last() const	// each requester's
	{
		std::vector<RequestMark> out;
		for (const auto &[q, m] : last_)
			out.push_back(m);
		return out;
	}
	size_t lines() const { return lines_; }

private:
	std::map<int32_t, RequestMark> last_;	// by requester (-1: of top alone)
	size_t lines_ = 0;			// of the file
};

}	// namespace protocol
