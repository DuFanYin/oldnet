// How the pulling of what a request waits for goes at this node (asked_peers.h).
#include "protocol/node/delivery/asked_peers.h"

#include <algorithm>

namespace protocol {

bool AskedPeers::overdue(int x, const NodeClock &clock, const Settings &set) const
{
	auto p = pulled_at.find(x);
	if (p == pulled_at.end())
		return false;
	const int k = std::min(unanswered(x), 6);
	return clock.reached(p->second + std::min<uint64_t>(ms_ns(set.poll_ms), (ms_ns(set.missing_timeout_ms) + answer_time(x, set)) << k));
}

bool AskedPeers::ask_due(int x, const NodeClock &clock, const Settings &set) const
{
	if (pulled_at.count(x))
		return overdue(x, clock, set);
	auto a = asked.find(x);
	if (a == asked.end() || !a->second.answered || a->second.again)
		return true;
	return clock.reached(a->second.answered + ms_ns(set.poll_ms));
}

void AskedPeers::asked_now(int x, uint64_t now)
{
	Peer &a = asked[x];
	a.unanswered = pulled_at.count(x) ? a.unanswered + 1 : 0;
	a.again = false;
	pulled_at[x] = now;
}

void AskedPeers::answered(int x, uint64_t now)
{
	if (auto p = pulled_at.find(x); p != pulled_at.end()) {
		answered_in[x] = now - std::min(now, p->second);
		pulled_at.erase(p);
	}
	Peer &a = asked[x];
	a.answered = now;
	a.unanswered = 0;
}

void AskedPeers::answered_by_value(int x, uint64_t now)
{
	auto p = pulled_at.find(x);
	if (p == pulled_at.end())
		return;
	answered_in[x] = now - std::min(now, p->second);
	pulled_at.erase(p);
	if (auto a = asked.find(x); a != asked.end())
		a->second.unanswered = 0;
}

bool AskedPeers::asked_for(const ValueName &grp, const NodeClock &clock, const Settings &set, const Receiving &receiving) const
{
	const int x = receiving.asked_of(grp);
	if (x < 0 || !pulled(x) || overdue(x, clock, set))
		return false;
	return unanswered(x) == 0;
}

}	// namespace protocol
