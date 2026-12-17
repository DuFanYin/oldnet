// A request's clients as this node knows them (Polling, the client's role, and the request's life on a node:
// docs/protocol.md). Three facts: when a client's message about the request last got to this node, itself or through
// other nodes (the age a node passes on, which only a client makes newer; at first when the request came), each client
// it heard itself, and when, and the place in the request's order of succession a client told it; and whether the
// request is at its start here (it came from its requester, no client heard of since). What the node draws
// from them: the age it passes on; whether the request has expired (no client heard of for Settings::expire_s); the
// clients heard lately, to whom it gives the request's tokens and of whom it asks the request; when it would take the
// client's role over.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace protocol {

class RequestClients {
public:
	// a request this node knows from now on: its clients last heard of `since` (now, or what the message that told
	// of it says); at the request's start if it came from its requester (no client can have begun: start); its place
	// in the request's order of succession as the layout gives it (layout_place), until a client tells it one
	explicit RequestClients(uint64_t since = 0, int32_t place = 0, bool from_requester = false)
		: last_(since), place_(place), heard_requester_only_(from_requester)
	{
	}

	// a client's message came to this node itself
	void heard_from(int client, uint64_t now)
	{
		heard_[client] = now;
		heard_requester_only_ = false;
	}
	// a message says a client was heard of at `seen` (by this node, or by the node that passed it on): never older
	void heard_of(uint64_t seen) { last_ = std::max(last_, seen); }
	// a client told this node its place in the request's order of succession (PollData::place; -1: none)
	void placed(int32_t place)
	{
		if (place >= 0)
			place_ = place;
	}

	uint64_t last() const { return last_; }
	// the request came from its requester, and no client of it has been heard here since: it is at its start
	bool heard_requester_only() const { return heard_requester_only_; }
	// how long ago, in seconds and rounded up, a client was last heard of: what a message from this node says of the
	// request (MsgHeader::age)
	uint16_t age(uint64_t now) const
	{
		return (uint16_t)std::min<uint64_t>(65535, (now - last_ + 999999999ULL) / 1000000000ULL);
	}
	// no client heard of for `life` (Settings::expire_s): the request goes
	bool expired(uint64_t now, uint64_t life) const { return now - last_ > life; }
	int32_t place() const { return place_; }
	// When this node, if it can be spared from its shard, takes the request's client role over (protocol/succession.h):
	// at the request's start the first in the order at once, the others once they have heard of no client for gone_ns
	// (as later: one may have begun, and be gone or cut off from them), and then their place times a poll round
	// (round_ns). A node cut off from the client but hearing of it through others (heard_of) never does.
	uint64_t takes_over_at(uint64_t gone_ns, uint64_t round_ns) const
	{
		return last_ + (heard_requester_only_ && place_ == 0 ? 0 : gone_ns) + (uint64_t)place_ * round_ns;
	}
	// the clients this node heard itself within `within` of now, by number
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
	bool heard_requester_only_;
};

}	// namespace protocol
