// The node's invariants (node_checks.h).
#include "protocol/node/node_checks.h"

#include <format>
#include <iterator>

namespace protocol {

NodeObservation observe(const Node &n)
{
	const Assignment &m = n.assignment();
	NodeObservation f;
	f.id = n.id;
	f.home = n.layout.home(n.id);
	f.ready = m.ready();
	f.weights_phase = m.weights_phase();
	f.shard = m.shard();
	f.weights = m.weights();
	f.coordinators = m.coordinators();
	for (const auto &[r, d] : n.requests()) {
		const NodeRequest &c = d.request;
		f.requests[r] = NodeObservation::Request{ c.shape().has_request(), c.attempt(), c.heard.peers.low_watermark(), c.over(), c.kv_cache().held(),
						    c.kv_cache().done(), c.computing().on(), c.computing().step(), c.wait().values().size(),
						    c.values().size(), !d.receiving.none_incoming(), d.catching.catching_up(), d.catching.caught_up() };
	}
	f.pushing_kept = n.pushing().requests_kept();
	f.policies_kept = n.policies().requests_kept();
	return f;
}

std::vector<std::string> NodeChecks::check(const Node &n)
{
	if (!n.clock().started())
		return {};
	return check(observe(n));
}

std::vector<std::string> NodeChecks::check(const NodeObservation &f)
{
	std::vector<std::string> bad;
	auto say = [&]<class... A>(std::format_string<A...> fmt, A &&...a) {
		std::string line = std::format("node {}: invariant: ", f.id);
		std::format_to(std::back_inserter(line), fmt, std::forward<A>(a)...);
		bad.push_back(line);
	};
	using Weights = Assignment::Weights;
	const bool holds_coordinators = !f.coordinators.empty();
	// Where it is: ready only on weights loaded, and not while its device holds a coordinator; on no shard exactly while it
	// holds one; waiting to load again only its home shard
	if (f.ready && (f.weights_phase != Weights::loaded || holds_coordinators))
		say("ready with its weights {}, holding {} coordinators", f.weights_phase == Weights::loaded ? "loaded" : "not loaded",
		    f.coordinators.size());
	if ((f.shard < 0) != holds_coordinators)
		say("on shard {}, holding {} coordinators", f.shard, f.coordinators.size());
	if (f.weights_phase == Weights::retry && f.weights != f.home)
		say("waits to load shard {} again, not its home shard {}", f.weights, f.home);
	// pushing keeps nothing of a request the node does not have (delivery's things live and go with the request:
	// RequestDelivery; pushing keeps its own, by the request's id, and is told when one goes: Pushing::request_gone)
	for (uint32_t r : f.pushing_kept)
		if (!f.requests.count(r))
			say("pushing keeps something of request {}, which it does not know", r);
	for (uint32_t r : f.policies_kept)	// ... nor do the policies (a take-over wait)
		if (!f.requests.count(r))
			say("the policies keep something of request {}, which it does not know", r);
	// the coordinator's role: a request it holds the coordinator of is known here, the request itself with it
	for (uint32_t r : f.coordinators) {
		auto it = f.requests.find(r);
		if (it == f.requests.end() || !it->second.has_request)
			say("holds the coordinator of request {}, which it {}", r, it == f.requests.end() ? "does not know" : "lacks");
	}
	for (auto it = seen.begin(); it != seen.end();)
		it = f.requests.count(it->first) ? std::next(it) : seen.erase(it);
	for (const auto &[r, c] : f.requests) {
		// a request's attempt only grows; its low watermark (LowWatermark: the greatest lowest progress its coordinator told)
		// is never below the attempt's start, and in an attempt never goes back (Retain drops what is before it)
		const int32_t start = attempt_start(c.attempt), low_watermark = c.low_watermark;
		auto a = seen.find(r);
		if (a != seen.end() && c.attempt < a->second.attempt)
			say("request {}: attempt {} after {}", r, c.attempt, a->second.attempt);
		if (low_watermark < start)
			say("request {}: low watermark {} before the attempt's start {}", r, low_watermark, start);
		if (a != seen.end() && c.attempt == a->second.attempt && low_watermark < a->second.low_watermark)
			say("request {}: low watermark {} after {} in attempt {}", r, low_watermark, a->second.low_watermark, c.attempt);
		seen[r] = Seen{ c.attempt, low_watermark };
		// over: its KV cache gone, no step computed, nothing waited for; of its values only the tokens stay (its other
		// coordinators may pull them), and none is coming
		if (c.over && (c.kv_cache_held || c.computing || c.waits))
			say("request {} is over, yet holds a KV cache ({:d}), computes ({:d}) or waits ({})", r, c.kv_cache_held, c.computing,
			    c.waits);
		if (c.over && (c.values || c.incoming))
			say("request {} is over, yet holds {} values or has one incoming ({:d})", r, c.values, c.incoming);
		// a KV cache only on a node ready on its shard, and not before the attempt's start (TakeStart, CatchUp: the
		// start's or later); a step computed only on it, the one after the KV cache's
		if (c.kv_cache_held && !f.ready)
			say("request {}: holds a KV cache after step {}, not ready", r, c.kv_cache_done);
		if (c.kv_cache_held && c.kv_cache_done < start)
			say("request {}: holds a KV cache after step {}, before the attempt's start {}", r, c.kv_cache_done, start);
		if (c.computing && (!f.ready || !c.kv_cache_held || c.computing_step != c.kv_cache_done + 1))
			say("request {}: computes step {}, ready {:d}, its KV cache {} after step {}", r, c.computing_step, f.ready,
			    c.kv_cache_held ? "held" : "not held", c.kv_cache_done);
		// caught up only after catching up
		if (c.caught_up && !c.catching_up)
			say("request {}: caught up, not catching up", r);
	}
	return bad;
}

std::string describe_wait(const RequestDelivery &d)
{
	const NodeRequest &c = d.request;
	std::string w;
	for (const ValueName &b : c.wait().values()) {
		if (b.slice)	// a slice: its number after the all-reduce's
			std::format_to(std::back_inserter(w), " {}.{}:{}@{}/{}[", b.kind, b.allreduce, b.slice - 1, b.at, b.step);
		else
			std::format_to(std::back_inserter(w), " {}.{}@{}/{}[", b.kind, b.allreduce, b.at, b.step);
		if (const MissingValue *no = c.heard.answers.missing(b))
			for (const auto &[x, a] : no->answers)
				std::format_to(std::back_inserter(w), "{}:{} ", x, (int)a);
		w += "]";
		if (w.size() > 300) {
			w += " ...";
			break;
		}
	}
	return std::format("attempt {} step {}{} ({}{}{}, all-reduce {}, last stage at {}, waits for{})", attempt_count(c.attempt()),
			   c.kv_cache().done(), c.kv_cache().held() ? "" : " (no KV cache)", c.computing().on() ? "computing" : "between steps",
			   d.asked.wide() ? ", pulling from everyone" : "", c.wait().lost() ? ", at a lost value" : "", c.computing().allreduce(),
			   c.heard.peers.last_stage_progress(c.attempt()), w);
}

}	// namespace protocol
