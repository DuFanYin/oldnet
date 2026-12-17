#include "protocol/device/client_roles.h"

#include <cstdio>
#include <string>

namespace protocol {

void ClientRoles::client_begins(uint64_t t, ClientStart &&s)
{
	now_ = t;
	const uint32_t r = s.req_id;
	if (clients_.count(r))
		return;
	auto c = std::make_unique<Client>(lay, set, net, lay.client_of(node), std::move(s));
	if (made)
		made(*c);
	net.log("client " + std::to_string(c->id) + ": request " + std::to_string(r) + ": begins on node " + std::to_string(node) +
		" with " + std::to_string(c->tokens().out().size()) + " tokens, attempt " +
		std::to_string(attempt_count(c->attempt())));
	c->start(t);
	clients_[r] = std::move(c);
}

void ClientRoles::client_ends(uint64_t t, uint32_t req_id)
{
	now_ = t;
	auto it = clients_.find(req_id);
	if (it == clients_.end())
		return;
	end(*it->second, "yields");
	clients_.erase(it);
}

// to the client of its request: every message to a client endpoint names it (the nodes' records and what they pass on
// too); one of a request whose client the device does not hold (any more) goes nowhere
void ClientRoles::message(uint64_t t, Msg &&m)
{
	now_ = t;
	auto it = clients_.find(m.h.req_id);
	if (it != clients_.end())
		it->second->message(t, std::move(m));
}

// every client's tick; one that is done goes, its node told
void ClientRoles::tick(uint64_t t)
{
	now_ = t;
	for (auto it = clients_.begin(); it != clients_.end();) {
		it->second->tick(t);
		if (it->second->told_done()) {
			const uint32_t r = it->first;
			end(*it->second, "done");
			it = clients_.erase(it);
			if (ended)
				ended(t, r);
		} else
			++it;
	}
}

// a client about to go (why: done, yields): what it did, logged and counted (ending)
void ClientRoles::end(const Client &c, const char *why)
{
	char buf[200];
	snprintf(buf, sizeof(buf), "client %d: request %u: ends on node %d (%s): attempt %llu, %zu recomputations, %llu assigns", c.id,
		 c.req_id, node, why, (unsigned long long)attempt_count(c.attempt()), c.counts().recomputations.size(),
		 (unsigned long long)c.counts().assigns);
	net.log(buf);
	if (ending)
		ending(c);
}

}	// namespace protocol
