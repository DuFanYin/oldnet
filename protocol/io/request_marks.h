// Request marks: what a node's storage keeps of the requests besides their logs. A mark is appended each time what the
// node says of a requester changes. Marks outlive the requests' logs: that a request ended is remembered for good
// (spec: Queue).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

struct RequestMark {
	RequestId request;		// the requester's latest request; those before it have ended
	// first: the step that yields its first token; n_gen: how many tokens it is to have (0: the request itself is
	// not held)
	int32_t first = 0, n_gen = 0;
	bool operator==(const RequestMark &) const = default;
};

inline constexpr size_t request_mark_bytes = 20;	// size of one mark in the storage

// The marks in a storage; of each requester the last one put counts. The file is compacted (rewritten with those alone)
// once it holds twice as many lines as requesters, and at least `fewest`: its length follows the number of requesters,
// however many requests come.
class RequestMarks {
public:
	static constexpr size_t fewest = 64;
	bool again() const { return lines_ >= std::max(fewest, 2 * last_.size()); }	// the next put compacts it
	// how many lines the next put writes
	size_t next_lines(const RequestMark &m) const { return again() ? last_.size() + !last_.count(m.request.requester) : 1; }
	void put(const RequestMark &m)
	{
		const size_t lines = next_lines(m);
		lines_ = again() ? lines : lines_ + lines;
		last_[m.request.requester] = m;
	}
	void found(const RequestMark &m)	// a line of the file, read back at startup
	{
		last_[m.request.requester] = m;
		lines_++;
	}
	std::vector<RequestMark> last() const	// each requester's last mark
	{
		std::vector<RequestMark> out;
		for (const auto &[q, m] : last_)
			out.push_back(m);
		return out;
	}
	size_t lines() const { return lines_; }

private:
	std::map<int32_t, RequestMark> last_;	// by requester
	size_t lines_ = 0;			// lines in the file
};

}	// namespace protocol
