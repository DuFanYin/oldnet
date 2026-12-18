// How many requests a node of stage 0 has in their prompt at once (Settings::prompts_at_once).
//
// Every node of a step's values keeps them for each request in its prompt; a step of a prompt's chunk is the most a
// node holds for a request. The requests go in one order every node takes alike: the request's key (when the
// coordinator began, by its clock), then the request's number.
//
// A node of stage 0 starts a request's step 0 only if
//   (a) fewer than prompts_at_once requests it knows and has not seen through their prompt come before it,
//   (b) it holds fewer than prompts_at_once requests that it has started and are still in their prompt,
//   (c) no request before it is waiting here to be started.
// A node that holds just prompts_at_once when an earlier request comes gives one back (of those whose step 0 it has
// not done and has not heard done anywhere, the latest that comes after the earliest one waiting), to start again from
// the empty KV cache. A request heard to be through step 0 is taken up again whatever (a) and (b) say, and is never
// given back.
#include "protocol/node/prompt_admission.h"

#include <algorithm>

namespace protocol {

static bool before(const NodeRequest &a, const NodeRequest &b)
{
	return a.shape.request().key != b.shape.request().key ? a.shape.request().key < b.shape.request().key : a.id < b.id;
}

// Through its prompt: the last stage is far enough on in this attempt that the values of the prompt's
// last chunk go (they are kept until every shard's progress is retention_chunks steps past them), or has done the
// request's last step. Not when it has done the prompt's last step: those values are the most a node keeps
// of a request, and while the nodes are busy with other prompts the next step can be long in coming.
bool PromptAdmission::finished(const NodeRequest &c) const
{
	return !c.shape.has_request() || c.over || c.peers.last_stage_progress(c.attempt) >= std::min(c.shape.last(), c.shape.M() - 1 + set.retention_chunks);
}

bool PromptAdmission::passed(const NodeRequest &c) const
{
	if (c.kv_cache.done() >= 0 || c.peers.last_stage_progress(c.attempt) >= 0)
		return true;
	for (const auto &[x, p] : c.peers.all())
		if (p.attempt == c.attempt && p.done != no_step && p.done >= 0)
			return true;
	return false;
}

bool PromptAdmission::holds(const NodeRequest &c) const
{
	return c.shape.has_request() && !finished(c) && (c.kv_cache.done() >= 0 || c.computing.computing(0));
}

bool PromptAdmission::waits(const NodeRequest &c) const
{
	return c.shape.has_request() && !finished(c) && c.kv_cache.held() && c.kv_cache.done() == -1 && !c.computing.on() && !passed(c);
}

bool PromptAdmission::admitted(const NodeRequest &c) const
{
	if (passed(c))
		return true;
	int earlier = 0, held = 0;
	for (const auto &[k, d] : requests) {
		if (&d == &c || !d.shape.has_request() || finished(d))
			continue;
		if (before(d, c)) {
			if (waits(d))
				return false;	// (c)
			earlier++;
		}
		if (holds(d))
			held++;
	}
	return earlier < set.prompts_at_once && held < set.prompts_at_once;
}

std::optional<PromptAdmission::GiveBack> PromptAdmission::to_give_back() const
{
	int held = 0;
	const NodeRequest *first = nullptr;
	for (const auto &[k, d] : requests) {
		if (holds(d))
			held++;
		if (waits(d) && (!first || before(d, *first)))
			first = &d;
	}
	if (held != set.prompts_at_once || !first)
		return std::nullopt;
	const NodeRequest *back = nullptr;
	for (const auto &[k, d] : requests)
		if (d.computing.computing(0) && d.kv_cache.done() == -1 && holds(d) && !passed(d) && before(*first, d) &&
		    (!back || before(*back, d)))
			back = &d;
	if (!back)
		return std::nullopt;
	return GiveBack{ back->id, first->id };
}

}	// namespace protocol
