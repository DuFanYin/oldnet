// The integrated model's actions at a node on a request's life (actions.h).
#include "protocol/node/request/actions.h"

#include <format>
#include <string>

namespace protocol {

void RequestActions::learn(NodeRequest &c, uint32_t id, uint64_t attempt)
{
	c.id_ = id;
	c.attempt_ = attempt;
	c.t_attempt_ = node.now();
	c.heard.peers.attempt_begins(attempt);
	if (log.tracing())	// Drop: one line for each change that drops values
		c.values_.tell_drops([this, &c](const std::vector<ValueName> &gone) {
			std::string names;
			for (const ValueName &n : gone)
				names += (names.empty() ? "" : ",") + trace_name(n);
			log.transition("Drop", c.id(), c.attempt(), "values={} low_watermark={}", names, c.heard.peers.low_watermark());
		});
	log.transition("LearnRequest", id, attempt);
}

// A node learns the prompt's steps and the last step once, from the request or from a node that knows them (in a value
// handed on, in a snapshot). A sender that does not know them takes nothing away, and two who know must agree.
void RequestActions::shape_in(NodeRequest &c, int32_t M, int32_t last)
{
	if (c.shape_.shape_in(M, last) == RequestShape::Fit::wrong)
		log.logf("WRONG: request {}: {} steps of prompt and last step {}, had {} and {}", c.id(), M, last, c.shape().M(), c.shape().last());
}

std::optional<std::vector<int32_t>> RequestActions::pull_request(NodeRequest &c, const Msg &m)
{
	Request r;
	if (!unpack_request(m.data, r) || r.n_gen < 1 || r.prompt.empty())
		return std::nullopt;
	const size_t prompt = r.prompt.size();
	const int n_gen = r.n_gen;
	RequestShape::Taken t = c.shape_.take(std::move(r), node.set.n_ctx);
	if (!t.fits) {
		if (t.first_too_long)
			log.logf("request {}: {} prompt tokens and {} to generate do not fit in {} positions: not taken", c.id(), prompt,
				 n_gen, node.set.n_ctx);
		return std::nullopt;
	}
	if (t.fit == RequestShape::Fit::wrong)
		log.logf("WRONG: request {}: {} steps of prompt and last step {}, had {} and {}", c.id(), t.M, t.last, c.shape().M(), c.shape().last());
	log.transition("PullRequest", c.id(), c.attempt());
	return std::move(t.tokens);
}

void RequestActions::take(NodeRequest &c, const ValueName &n, Msg &&m, int from)
{
	log.transition("Take", c.id(), c.attempt(), "value={} from={}", trace_name(n), from);
	c.values_.came(n, std::move(m), node.now(), node.roles(), node.shard);
}

ValueStore::TokenIn RequestActions::take_token(NodeRequest &c, int32_t step, int32_t token, uint64_t made, bool mine, int from)
{
	const ValueStore::TokenIn in = c.values_.set_token(step, token, made, mine, c.attempt_, node.now());
	if (in.fresh && from >= 0)
		log.transition("Take", c.id(), c.attempt(), "value={} from={}", trace_name(ValueName{ v_token, 0, 0, step }), from);
	if (in.wrong)
		log.logf("WRONG: request {} step {}: token {}, had {}", c.id(), step, token, in.had);
	if (in.news)
		c.heard.peers.raise_last_stage_watermark(step);
	return in;
}

// A new version of the KV cache (what the compute side gives back of an older one is not taken:
// Node::request_of_kv_cache), which holds nothing
void RequestActions::drop_kv_cache(NodeRequest &c)
{
	if (c.kv_cache_.held() || c.computing_.on() || c.head_.step() != no_step)
		cmp.forget(c.id_);
	c.head_.ends();
	c.kv_cache_.forget();
	c.computing_.ends(c.values_);
	c.kv_cache_.snapshot_ends();
	c.kv_cache_.checkpoint_snapshot_ends();
	wait_ends(c);
}

void RequestActions::lose_kv_cache(NodeRequest &c)
{
	log.logf("request {}: the compute side lost its KV cache at step {}", c.id(), c.kv_cache().done());
	log.transition("LoseKvCache", c.id(), c.attempt(), "step={}", c.kv_cache().done());
	drop_kv_cache(c);
}

void RequestActions::give_back(NodeRequest &c, uint32_t first)
{
	log.logf("gives back request {} for {} (M46)", c.id(), first);
	log.transition("GiveBackRequest", c.id(), c.attempt(), "for={}", first);
	drop_kv_cache(c);
	c.kv_cache_.hold_empty_kv_cache(node.now());	// the empty KV cache: a prompt is never started from a checkpoint
}

// Follow the attempt: the request is computed again from the attempt's start: the empty KV cache, or the checkpoint of the
// attempt's start step. Its values go with the KV cache, but the tokens (the integrated model's Follow): every shard's
// progress is at the start in the new attempt, so each value after it is made again there by its own shard, and kept by
// its makers by retention; one before it no shard needs (stage 0 takes the collected tokens). A value made in the new
// attempt that came before this node followed it goes too: pulled again of its makers if needed. The last stage and
// every shard are at the start: the attempt starts after it; nothing is told of the locations in it (Locations, The
// attempt's start).
void RequestActions::follow(NodeRequest &c, uint64_t attempt)
{
	const uint64_t was = c.attempt_;
	c.values_.drop_values();
	c.attempt_ = attempt;
	c.t_attempt_ = node.now();
	log.transition("Follow", c.id(), c.attempt(), "from_attempt={} kv_cache=none", attempt_count(was));
	c.heard.peers.attempt_begins(attempt);
	c.heard.start.attempt_begins();
}

void RequestActions::end(NodeRequest &c)
{
	c.values_.drop_values();
	c.heard.head_demands.clear();
	c.over_ = true;
	log.transition("EndRequest", c.id(), c.attempt());
}

void RequestActions::expire(const NodeRequest &c)
{
	log.transition("ExpireRequest", c.id(), c.attempt());
}

bool RequestActions::wait_for(NodeRequest &c, std::vector<ValueName> w)
{
	if (!c.wait_.wait_for(std::move(w), node.now()))
		return false;
	c.heard.answers.clear();
	return true;
}

void RequestActions::wait_ends(NodeRequest &c)
{
	c.wait_.wait_ends(node.now());
	c.heard.answers.clear();
}

// Retain: what nobody can need any more goes (ValueStore::drop_outside_retention: by retention, on a shard or not, with a
// KV cache or without). The head's values of no KV cache, on a node of a stage before the last, whatever its KV cache
// (ValueStore::drop_head_values): the last stage's input to the head goes once the last stage has done its step (it has
// the token then), as do the partial sums of the head of that step asked for (HeadDemands); this node's partial sum of
// the head stays as long as what it made (Retain).
std::optional<int32_t> RequestActions::drop_values(NodeRequest &c)
{
	const ValueRoles r = node.roles();
	c.values_.drop_outside_retention(c.heard.peers.low_watermark(), works_from(c), c.shape_.M(), r, node.set);
	if (node.shard < 0 || node.layout.last_stage(node.shard))
		return std::nullopt;
	const int32_t last_stage_progress = c.heard.peers.last_stage_progress(c.attempt_);
	c.values_.drop_head_values(last_stage_progress, c.shape_.M(), r, node.set);
	c.heard.head_demands.drop_through(last_stage_progress);
	return last_stage_progress;
}

void RequestActions::declare_lost(NodeRequest &c, const ValueName &n)
{
	if (!c.wait().waits_for(n) || c.wait().lost())	// its guard: of what it waits for, not lost yet (that n is lost is
		return;					// lost_value's to judge, by its locations' answers)
	c.wait_.lost_at(node.now());
	log.transition("DeclareLost", c.id(), c.attempt(), "value={}", trace_name(n));
	log.logf("request {}: a lost value at step {} (attempt {}): value {}.{}{} of {}, the last stage at {}", c.id(), n.step,
		 attempt_count(c.attempt()), n.kind, n.allreduce, n.slice ? std::format(" slice {}", n.slice - 1) : "", n.at,
		 c.heard.peers.last_stage_progress(c.attempt()));
}

}	// namespace protocol
