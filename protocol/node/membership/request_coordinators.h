// A request's coordinators as this node knows them (Polling, the coordinator's role, and the request's life on a node:
// docs/protocol.md). Three facts: when a coordinator's message about the request last got to this node, itself or through
// other nodes (the age a node passes on, which only a coordinator makes newer; at first when the request came), each coordinator
// it heard itself, and when, and the place in the request's order of succession a coordinator told it; and whether the
// request is at its start here (it came from its requester, no coordinator heard of since). What the node draws
// from them: the age it passes on; whether the request has expired (no coordinator heard of for Settings::expire_s); the
// coordinators heard lately, to whom it gives the request's tokens and of whom it asks the request; when it would take the
// coordinator's role over.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace protocol {

class RequestCoordinators {
public:
	// a request this node knows from now on: its coordinators last heard of `since` (now, or what the message that told
	// of it says); at the request's start if it came from its requester (no coordinator can have begun: start); its place
	// in the request's order of succession as the layout gives it (layout_place), until a coordinator tells it one
	explicit RequestCoordinators(uint64_t since = 0, int32_t place = 0, bool start = false)
		: last_(since), place_(place), start_(start)
	{
	}

	// a coordinator's message came to this node itself
	void heard_from(int coordinator, uint64_t now)
	{
		heard_[coordinator] = now;
		start_ = false;
	}
	// a message says a coordinator was heard of at `seen` (by this node, or by the node that passed it on): never older
	void heard_of(uint64_t seen) { last_ = std::max(last_, seen); }
	// a coordinator told this node its place in the request's order of succession (PollData::place; -1: none)
	void set_place(int32_t place)
	{
		if (place >= 0)
			place_ = place;
	}

	uint64_t last() const { return last_; }
	// the coordinator it heard itself last (-1: none)
	int last_heard() const
	{
		auto it = std::max_element(heard_.begin(), heard_.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
		return it != heard_.end() ? it->first : -1;
	}
	// how long ago, in seconds and rounded up, a coordinator was last heard of: what a message from this node says of the
	// request (MsgHeader::age)
	uint16_t age(uint64_t now) const
	{
		return (uint16_t)std::min<uint64_t>(65535, (now - last_ + 999999999ULL) / 1000000000ULL);
	}
	// no coordinator heard of for `life` (Settings::expire_s): the request goes
	bool expired(uint64_t now, uint64_t life) const { return now - last_ > life; }
	int32_t place() const { return place_; }
	// When this node, if it can be spared from its shard, takes the request's coordinator role over (protocol/succession.h):
	// at the request's start the first in the order at once, the others once they have heard of no coordinator for failure_timeout_ns
	// (as later: one may have begun, and have failed or cut off from them), and then their place times a poll round
	// (round_ns). A node cut off from the coordinator but hearing of it through others (heard_of) never does.
	uint64_t takes_over_at(uint64_t failure_timeout_ns, uint64_t round_ns) const
	{
		return last_ + (start_ && place_ == 0 ? 0 : failure_timeout_ns) + (uint64_t)place_ * round_ns;
	}
	// the coordinators this node heard itself within `within` of now, by number
	std::vector<int> heard_within(uint64_t now, uint64_t within) const
	{
		std::vector<int> out;
		for (const auto &[cl, t] : heard_)
			if (now - t <= within)
				out.push_back(cl);
		return out;
	}

private:
	uint64_t last_;
	std::map<int, uint64_t> heard_;
	int32_t place_;
	bool start_;
};

}	// namespace protocol
