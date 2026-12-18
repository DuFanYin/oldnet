// What this node heard from each node and client, and sent them (contacts.h).
#include "protocol/node/membership/contacts.h"

using namespace base;

namespace protocol {

const Contact &Contacts::of(int n) const
{
	static const Contact none;
	if (lay.is_node(n))
		return nodes[n];
	auto it = others_.find(n);
	return it != others_.end() ? it->second : none;
}

bool Contacts::hears(int n, uint64_t now) const
{
	if (lay.is_node(n))
		return nodes[n].hears(set, now);
	auto it = others_.find(n);
	return it != others_.end() && it->second.hears(set, now);
}

void Contacts::heard_from(const ReturnPath &from, bool heard_you, uint64_t now)
{
	if (lay.is_node(from.src))
		nodes[from.src].heard_from(now, from.straight(), heard_you, from.via);
	else
		others_[from.src].heard_from(now, from.straight(), heard_you, from.via);
}

void Contacts::sent_to(int n, uint64_t now)
{
	if (lay.is_node(n))
		nodes[n].sent_to(now);
	else if (auto it = others_.find(n); it != others_.end())
		it->second.sent_to(now);
}

bool Contacts::relay_due(int n, uint64_t now, uint64_t since)
{
	Contact &l = lay.is_node(n) ? nodes[n] : others_[n];
	return l.relay_due(set, now, since, l.there(set, now));
}

void Contacts::expire_others(uint64_t now)
{
	std::erase_if(others_, [&](const auto &e) { return now - e.second.heard > s_ns(set.expire_s); });
}

}	// namespace protocol
