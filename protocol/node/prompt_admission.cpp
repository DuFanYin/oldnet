// How many requests a node of stage 0 has in their prompt at once (Settings::prompts_at_once).
//
// Every node of a step's values keeps them for each request in its prompt; a step of a
// prompt's chunk is the most a node holds for a request.
// Stage 0 starts a request's step 0, so that is where the number is kept to. Not "while the
// memory lasts": that waits on how other requests go, and two shards each full of a different
// request would wait on each other. The order is one every node takes alike: the request's key
// (when the client began, by its clock), then the request's number.
//
// A node of stage 0 starts a request's step 0 only if
//   (a) fewer than prompts_at_once requests it knows and has not seen through their prompt come before it,
//   (b) it holds fewer than prompts_at_once requests that it has started and are still in their prompt,
//   (c) no request before it is waiting here to be started.
// Nodes learn of requests at different times: one may start a later request, and be full
// when an earlier one comes. Then, if that makes room (it holds just prompts_at_once), it gives one back: of those it holds whose step 0 it has not done
// and has not heard done anywhere, the latest that comes after the earliest one waiting; it starts
// again from the empty state, so nothing but the work done goes.
// It can give one back that another node has already got through step 0 with this one's partial sum: that
// node cannot give it back any more (its own step 0 is done), and would wait for this shard while
// holding its place. So a request heard to be through step 0 (a record of this attempt says a
// node has done step 0, or the last stage is beyond it) is taken up again whatever (a) and (b) say,
// and is never given back. That can make a node hold more than prompts_at_once: one more for each that it gave
// back and came back so; and one more for each request recomputed from a checkpoint within its prompt after it was
// through it, whose new attempt starts beyond step 0, so that it is through step 0 at once and goes on. While it holds
// more, giving one back would make no room, and it waits for those (they are through step 0, so they go on). The
// tests: test_admit (tests/protocol/node/prompt_admission_test.cpp).
#include "protocol/node/prompt_admission.h"

#include <algorithm>

namespace protocol {

static bool before(const NodeRequest &a, const NodeRequest &b)
{
	return a.shape.request().key != b.shape.request().key ? a.shape.request().key < b.shape.request().key : a.id < b.id;
}

// Through its prompt: the last stage is far enough on in this attempt that the values of the prompt's
// last chunk go (they are kept until every shard's front is chunks_kept steps past them), or has done the
// request's last step. Not when it has done the prompt's last step: those values are the most a node keeps
// of a request, and while the nodes are busy with other prompts the next step can be long in coming.
bool PromptAdmission::finished(const NodeRequest &c) const
{
	return !c.shape.has_request() || c.over || c.peers.top(c.attempt) >= std::min(c.shape.last(), c.shape.M() - 1 + set.chunks_kept);
}

bool PromptAdmission::passed(const NodeRequest &c) const
{
	if (c.state.done() >= 0 || c.peers.top(c.attempt) >= 0)
		return true;
	for (const auto &[x, p] : c.peers.all())
		if (p.attempt == c.attempt && p.done != NO_STATE && p.done >= 0)
			return true;
	return false;
}

bool PromptAdmission::holds(const NodeRequest &c) const
{
	return c.shape.has_request() && !finished(c) && (c.state.done() >= 0 || c.computing.computing(0));
}

bool PromptAdmission::waits(const NodeRequest &c) const
{
	return c.shape.has_request() && !finished(c) && c.state.held() && c.state.done() == -1 && !c.computing.on() && !passed(c);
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
		if (d.computing.computing(0) && d.state.done() == -1 && holds(d) && !passed(d) && before(*first, d) &&
		    (!back || before(*back, d)))
			back = &d;
	if (!back)
		return std::nullopt;
	return GiveBack{ back->id, first->id };
}

}	// namespace protocol
