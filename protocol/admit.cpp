// M46: how many requests a node of stage 0 has in their prompt at once (Settings::n_pre).
//
// Every node of a step's values keeps them for each request in its prompt; a step of a
// prompt's chunk is the most a node holds for a request (the design notes 11.1).
// Stage 0 starts a request's step 0, so that is where the number is kept to. Not "while the
// memory lasts": that waits on how other requests go, and two shards each full of a different
// request would wait on each other. The order is one every node takes alike: the request's key
// (when the client began, by its clock), then the request's number.
//
// A node of stage 0 starts a request's step 0 only if
//   (a) fewer than n_pre requests it knows and has not seen through their prompt come before it,
//   (b) it holds fewer than n_pre requests that it has started and are still in their prompt,
//   (c) no request before it is waiting here to be started.
// Nodes learn of requests at different times: one may start a later request, and be full
// when an earlier one comes. Then, if that makes room (it holds just n_pre), it gives one back: of those it holds whose step 0 it has not done
// and has not heard done anywhere, the latest that comes after the earliest one waiting; it starts
// again from the empty state, so nothing but the work done goes.
// It can give one back that another node has already got through step 0 with this one's partial sum: that
// node cannot give it back any more (its own step 0 is done), and would wait for this shard while
// holding its place. So a request heard to be through step 0 (a record of this attempt says a
// node has done step 0, or the last stage is beyond it) is taken up again whatever (a) and (b) say,
// and is never given back. That can make a node hold more than n_pre: one more for each that it gave
// back and came back so; while it holds more, giving one back would make no room, and it waits for
// those (they are through step 0, so they go on). The checks: a local tool --flags local.
#include "protocol/node.h"

static bool before(const RequestState &a, const RequestState &b)
{
	return a.known.req.key != b.known.req.key ? a.known.req.key < b.known.req.key : a.id < b.id;
}

// Through its prompt: the last stage is far enough on in this attempt that the values of the prompt's
// last chunk go (they are kept chunks_kept steps), or has done the request's last step. Not when it
// has done the prompt's last step: those values are the most a node keeps of a request, and
// while the nodes are busy with other prompts the next step can be long in coming.
bool NodeProtocol::finished(const RequestState &c) const
{
	return !c.known.has_req || c.over || top(c) >= std::min(c.known.last, c.known.M - 1 + set.chunks_kept);
}

// some node is through step 0 in this attempt
bool NodeProtocol::passed(const RequestState &c) const
{
	if (c.state.done >= 0 || top(c) >= 0)
		return true;
	for (const auto &[x, p] : c.heard.peers)
		if (p.attempt == c.attempt && p.done != NO_STATE && p.done >= 0)
			return true;
	return false;
}

// started here, still in its prompt
bool NodeProtocol::holds(const RequestState &c) const
{
	return c.known.has_req && !finished(c) && (c.state.done >= 0 || (c.computing.on && c.computing.step == 0));
}

// to be started here
bool NodeProtocol::waits(const RequestState &c) const
{
	return c.known.has_req && !finished(c) && c.state.held && c.state.done == -1 && !c.computing.on && !passed(c);
}

bool NodeProtocol::admitted(const RequestState &c) const
{
	if (passed(c))
		return true;
	int earlier = 0, held = 0;
	for (const auto &[k, d] : requests) {
		if (&d == &c || !d.known.has_req || finished(d))
			continue;
		if (before(d, c)) {
			if (waits(d))
				return false;	// (c)
			earlier++;
		}
		if (holds(d))
			held++;
	}
	return earlier < set.n_pre && held < set.n_pre;
}

void NodeProtocol::give_back()
{
	int held = 0;
	const RequestState *first = nullptr;
	for (const auto &[k, d] : requests) {
		if (holds(d))
			held++;
		if (waits(d) && (!first || before(d, *first)))
			first = &d;
	}
	if (held != set.n_pre || !first)
		return;
	RequestState *back = nullptr;
	for (auto &[k, d] : requests)
		if (d.computing.on && d.computing.step == 0 && d.state.done == -1 && holds(d) && !passed(d) && before(*first, d) &&
		    (!back || before(*back, d)))
			back = &d;
	if (!back)
		return;
	logf("gives back request %u for %u (M46)", back->id, first->id);
	drop_state(*back);
	back->state.held = true;		// the empty state: a prompt is never started from a checkpoint
}
