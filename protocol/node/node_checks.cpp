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
	for (auto it = seen.begin(); it != seen.end();)
		it = n.requests().count(it->first) ? std::next(it) : seen.erase(it);
	for (const auto &[r, c] : n.requests()) {
		// a request's attempt only grows; its window (Window: the least front its client told) is never below the
		// attempt's start, and in an attempt never goes back (Keep drops what is before it)
		const int32_t start = attempt_start(c.attempt), window = c.peers.least_front();
		auto a = seen.find(r);
		if (a != seen.end() && c.attempt < a->second.attempt)
			say("request %u: attempt %llu after %llu", r, (unsigned long long)c.attempt,
			    (unsigned long long)a->second.attempt);
		if (window < start)
			say("request %u: window %d before the attempt's start %d", r, window, start);
		if (a != seen.end() && c.attempt == a->second.attempt && window < a->second.window)
			say("request %u: window %d after %d in attempt %llu", r, window, a->second.window,
			    (unsigned long long)c.attempt);
		seen[r] = Seen{ c.attempt, window };
		// over: its state gone, no step computed, nothing waited for; of its values only the tokens stay (its other
		// clients may pull them), and none is coming
		if (c.over && (c.state.held() || c.computing.on() || !c.wait.values().empty()))
			say("request %u is over, yet holds a state (%d), computes (%d) or waits (%zu)", r, c.state.held(), c.computing.on(),
			    c.wait.values().size());
		if (c.over && (c.values.size() || !c.values.none_coming()))
			say("request %u is over, yet holds %zu values or has one coming (%d)", r, c.values.size(),
			    !c.values.none_coming());
		// a state only on a node ready on its shard, and not before the attempt's start (TakeStart, CatchUp: the
		// start's or later); a step computed only on it, the one after the state's
		if (c.state.held() && !m.ready())
			say("request %u: holds a state after step %d, not ready", r, c.state.done());
		if (c.state.held() && c.state.done() < start)
			say("request %u: holds a state after step %d, before the attempt's start %d", r, c.state.done(), start);
		if (c.computing.on() && (!m.ready() || !c.state.held() || c.computing.step() != c.state.done() + 1))
			say("request %u: computes step %d, ready %d, its state %s after step %d", r, c.computing.step(), m.ready(),
			    c.state.held() ? "held" : "not held", c.state.done());
		// caught up only after catching up
		if (c.state.caught_up() && !c.state.catching_up())
			say("request %u: caught up, not catching up", r);
	}
	return bad;
}

std::string describe_wait(const NodeRequest &c)
{
	std::string w;
	for (const ValueName &b : c.wait.values()) {
		char one[64];
		if (b.slice)	// a slice: its number after the all-reduce's
			snprintf(one, sizeof(one), " %d.%d:%d@%d/%d[", b.kind, b.allreduce, b.slice - 1, b.at, b.step);
		else
			snprintf(one, sizeof(one), " %d.%d@%d/%d[", b.kind, b.allreduce, b.at, b.step);
		w += one;
		if (const MissingValue *no = c.values.missing(b))
			for (const auto &[x, a] : no->answers)
				w += std::to_string(x) + ":" + std::to_string((int)a) + " ";
		w += "]";
		if (w.size() > 300) {
			w += " ...";
			break;
		}
	}
	char buf[512];
	snprintf(buf, sizeof(buf), "attempt %llu step %d%s (%s%s%s, all-reduce %d, last stage at %d, waits for%s)",
		 (unsigned long long)attempt_count(c.attempt), c.state.done(), c.state.held() ? "" : " (no state)",
		 c.computing.on() ? "computing" : "between steps", c.asked.wide() ? ", pulling from everyone" : "", c.wait.stuck() ? ", at a dead end" : "",
		 c.computing.allreduce(), c.peers.top(c.attempt), w.c_str());
	return buf;
}

}	// namespace protocol
