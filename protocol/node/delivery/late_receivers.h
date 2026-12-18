// The nodes and clients a request's pushes do not reach, which this node pushes to as well for a while (LateReceivers).
// A request's things, as all of them are (node_request.h): each reads only what its methods are given, and sends, logs and
// counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

struct ProtocolTest;

namespace protocol {

// Pushing to the late (LateReceivers): the nodes and clients that waited for a value this node made long ago and had
// none of it (the pushes do not reach them), and until when this node pushes to them too (PullServing::late weighs the
// evidence).
class LateReceivers {
public:
	// of the takers, those it pushes to as late now
	std::vector<int> pushed_to(const std::vector<int> &takers, uint64_t now) const;

	// x is shown late now: pushed to until `until`; true when it was not pushed to as late now
	bool late(int x, uint64_t now, uint64_t until);
	// the request is over: pushing to the late ends
	void clear() { push_to.clear(); }

private:
	friend struct ::ProtocolTest;
	std::map<int, uint64_t> push_to;	// by node or client, until when
};

}	// namespace protocol
