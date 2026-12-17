// The node's invariants (node_checks.h).
#include "protocol/node/node_checks.h"

#include <cstdio>

namespace protocol {

std::vector<std::string> NodeChecks::check(const Node &n)
{
	std::vector<std::string> bad;
	if (!n.clock().started())
		return bad;
	char buf[240];
	auto say = [&](const char *fmt, auto... a) {
		int k = snprintf(buf, sizeof(buf), "node %d: invariant: ", n.id);
		snprintf(buf + k, sizeof(buf) - k, fmt, a...);
		bad.push_back(buf);
	};
	using Weights = Membership::Weights;
	const Membership &m = n.membership();
	// Where it is: ready only on weights loaded, and not while its device holds a client; on no shard exactly while it
	// holds one; waiting to load again only its home shard
	if (m.ready() && (m.weights_phase() != Weights::LOADED || m.holds_clients()))
		say("ready with its weights %s, holding %zu clients", m.weights_phase() == Weights::LOADED ? "loaded" : "not loaded",
		    m.clients().size());
	if ((m.shard() < 0) != m.holds_clients())
		say("on shard %d, holding %zu clients", m.shard(), m.clients().size());
	if (m.weights_phase() == Weights::RETRY && m.weights() != n.lay.home(n.id))
		say("waits to load shard %d again, not its home shard %d", m.weights(), n.lay.home(n.id));
	// the client's role: a request it holds the client of is known here, the request itself with it
	for (uint32_t r : m.clients()) {
		auto it = n.requests().find(r);
		if (it == n.requests().end() || !it->second.shape.has_request())
			say("holds the client of request %u, which it %s", r, it == n.requests().end() ? "does not know" : "lacks");
	}
	for (auto it = attempts.begin(); it != attempts.end();)
		it = n.requests().count(it->first) ? std::next(it) : attempts.erase(it);
	for (const auto &[r, c] : n.requests()) {
		// a request's attempt only grows
		auto a = attempts.find(r);
		if (a != attempts.end() && c.attempt < a->second)
			say("request %u: attempt %llu after %llu", r, (unsigned long long)c.attempt, (unsigned long long)a->second);
		attempts[r] = c.attempt;
		// over: its state gone, no step computed, nothing waited for
		if (c.over && (c.state.held() || c.computing.on() || !c.wait.values().empty()))
			say("request %u is over, yet holds a state (%d), computes (%d) or waits (%zu)", r, c.state.held(), c.computing.on(),
			    c.wait.values().size());
		// a state only on a node ready on its shard; a step computed only on it, the one after the state's
		if (c.state.held() && !m.ready())
			say("request %u: holds a state after step %d, not ready", r, c.state.done());
		if (c.computing.on() && (!m.ready() || !c.state.held() || c.computing.step() != c.state.done() + 1))
			say("request %u: computes step %d, ready %d, its state %s after step %d", r, c.computing.step(), m.ready(),
			    c.state.held() ? "held" : "not held", c.state.done());
		// caught up only after catching up
		if (c.state.caught_up() && !c.state.catching_up())
			say("request %u: caught up, not catching up", r);
	}
	return bad;
}

}	// namespace protocol
