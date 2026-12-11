// Checkpoints (the design notes, section 15, M45): a request recomputed goes on from a
// step every shard has a checkpoint of, not from the empty state.
//
// A checkpoint X(q, i) is shard q's state after step i, with the request's tokens up to that step.
// Values are fixed (L1), so a checkpoint does not depend on the attempt it was taken in. The checkpoints are
// taken at the prompt's last step and every Settings::checkpoint_every generated tokens after it, by
// every node of the shard that does the step, and kept by the nodes that store the shard: a
// shard's nodes all gone is what makes a recomputation needed, so the checkpoint has to leave the shard. The
// shard's pusher sends it to them; a checkpoint lost on the way is one less copy (a matter of budget).
//
// A node tells its client the checkpoints it holds (with its record, in answer to a poll, like the shards
// it stores). The client's common checkpoint is the greatest step every shard has a checkpoint of on a node it
// heard from; it tells the nodes in its poll, and they drop the checkpoints older than the greatest
// common checkpoint they heard: the evidence that a checkpoint is no longer needed comes from the one who needs
// it. A client recomputes from its common checkpoint, or from the empty state when that is older than the
// common checkpoint it has told (those checkpoints may be gone already). The attempt carries the step it starts
// from (make_attempt). The common checkpoint belongs to an attempt (M48): a recomputation sets the client's to the
// new attempt's start, and so does a node that hears of the attempt; a node takes it only from a poll of
// its attempt. A checkpoint the client announced may have gone with the last node that held it, and the
// recomputation that found so must not be undone by nodes still going by it.
//
// A node that hears of an attempt that starts from step s takes its own checkpoint X(q, s) if it holds it;
// otherwise it pulls it by name (V_CHECKPOINT) from the nodes that store the shard and from those
// of its shard, and takes a node of its shard's state (state transfer) as before. Meanwhile its
// record says its state is usable. When every node that can have the checkpoint and is there has said it
// has not, the checkpoint is at a dead end: its record says unusable, and the client recomputes again. In
// the middle of an attempt, a node without a state takes its own latest checkpoint of its shard between the
// attempt's start and the last stage's step: near the front it catches up without a recomputation.
// Lacking one, it pulls the checkpoint of the attempt's start or of the common checkpoint it heard, the later
// (a checkpoint's push may have been lost: a node must not depend on it).
#include <algorithm>

#include "protocol/node.h"

// a checkpoint is taken after the prompt's last step and every checkpoint_every generated tokens after it; not
// after the request's last step (nothing comes after it)
bool NodeProtocol::checkpoint_step(const RequestState &c, int32_t i) const
{
	if (set.checkpoint_every <= 0 || c.M < 1 || i < c.M - 1 || i >= c.last)
		return false;
	return (i - (c.M - 1)) % set.checkpoint_every == 0;
}

// the nodes that can hold shard q's checkpoints: those that store its shard, and those on it
std::vector<int> NodeProtocol::checkpoint_holders(int32_t q) const
{
	std::vector<int> out;
	for (int n = 0; n < lay.N; n++)
		if (n != id && (directory[n].shard == q || lay.stores[n].count(q)))
			out.push_back(n);
	return out;
}

void NodeProtocol::keep_checkpoint(uint32_t req_id_, int32_t q, int32_t step, std::vector<char> data)
{
	auto &m = checkpoints[req_id_];
	if (m.count({ q, step }))
		return;
	if (store.checkpoint_put(req_id_, q, step, std::move(data)))
		m[{ q, step }] = now;
	else
		logf("request %u: shard %d's checkpoint at step %d could not be kept", req_id_, q, step);
	if (m.empty())
		checkpoints.erase(req_id_);
}

void NodeProtocol::drop_checkpoints(uint32_t req_id_, int32_t below)
{
	auto it = checkpoints.find(req_id_);
	if (it == checkpoints.end())
		return;
	for (auto s = it->second.begin(); s != it->second.end();) {
		if (s->first.second < below) {
			store.checkpoint_drop(req_id_, s->first.first, s->first.second);
			s = it->second.erase(s);
		} else
			++s;
	}
	if (it->second.empty())
		checkpoints.erase(it);
}

// The snapshot for a checkpoint is in: kept here, and sent to the nodes off the shard that store it
// (each its own copy, the storage takes the checkpoint itself)
void NodeProtocol::checkpoint_ready(RequestState &c, std::vector<char> &&blob)
{
	std::vector<char> data = pack_snapshot(state_of(c, c.done, std::move(blob)));
	if (pusher(c)) {
		Msg m = msg(K_CHECKPOINT, c.id, c.attempt);
		m.h.to = shard;
		m.h.step = (uint32_t)c.done;
		for (int n = 0; n < lay.N; n++)
			if (n != id && directory[n].shard != shard && lay.stores[n].count(shard)) {
				counts.checkpoints_pushed++;
				counts.checkpoints_pushed_bytes += data.size();
				Msg x = m;
				x.data = data;
				to(n, std::move(x), true);
			}
	}
	keep_checkpoint(c.id, shard, c.done, std::move(data));
}

// a checkpoint came: pushed to this node as one that stores the shard, or the answer to its pull
// (the storage takes its data, unless the node starts from it)
void NodeProtocol::checkpoint_msg(RequestState &c, Msg &m)
{
	const int32_t q = m.h.to, step = (int32_t)m.h.step;
	if (q < 0 || q >= lay.S || step < 0)
		return;
	const bool restore = fetching(c) && q == shard && step == fetch_step(c);
	if (step >= c.common && (stores.count(q) || q == shard)) {
		if (restore)
			keep_checkpoint(c.id, q, step, m.data);
		else
			keep_checkpoint(c.id, q, step, std::move(m.data));
	}
	if (restore)
		restore_checkpoint(c, step, m.data, m.h.src);
}

// A node without a state takes its own latest checkpoint of its shard from the attempt's start up to the
// last stage's step or the checkpoint it would pull (at an attempt's start: the checkpoint the attempt starts
// from); so does one whose state
// cannot go on or is far behind, when the checkpoint is farther on (as it takes a snapshot)
bool NodeProtocol::from_checkpoint(RequestState &c)
{
	if (!ready || (c.has_state && !(c.stuck || behind(c))) || c.computing)
		return false;
	auto it = checkpoints.find(c.id);
	if (it == checkpoints.end())
		return false;
	const int32_t s = attempt_start(c.attempt), hi = std::max({ s, top(c), fetch_step(c) });
	int32_t best = NO_STATE;
	for (const auto &[k, t] : it->second)
		if (k.first == shard && k.second >= s && k.second <= hi)
			best = std::max(best, k.second);
	if (best == NO_STATE || (c.has_state && best <= c.done))
		return false;
	std::vector<char> data;
	if (!store.checkpoint_get(c.id, shard, best, data)) {
		logf("request %u: its checkpoint at step %d cannot be read", c.id, best);
		it->second.erase({ shard, best });
		return false;
	}
	restore_checkpoint(c, best, data, -1);
	return c.has_state;
}

void NodeProtocol::restore_checkpoint(RequestState &c, int32_t step, const std::vector<char> &data, int from)
{
	Snapshot s;
	if (!unpack_snapshot(data, s))
		return;
	logf("request %u: starts from %s checkpoint at step %d", c.id, from < 0 ? "its own" : ("node " + std::to_string(from) + "'s").c_str(),
	     step);
	if (from >= 0)		// a node on the shard stores it: it keeps the checkpoint it fetched
		keep_checkpoint(c.id, shard, step, data);
	take_state(c, step, std::move(s));
}

// checkpoints of a request that has gone, or that this node does not know (it restarted): they go
// after Settings::expire_s from when they were put
void NodeProtocol::expire_checkpoints()
{
	const uint64_t life = (uint64_t)(set.expire_s * 1e9);
	for (auto it = checkpoints.begin(); it != checkpoints.end();) {
		if (requests.count(it->first)) {
			++it;
			continue;
		}
		for (auto s = it->second.begin(); s != it->second.end();) {
			if (now - s->second > life) {
				store.checkpoint_drop(it->first, s->first.first, s->first.second);
				s = it->second.erase(s);
			} else
				++s;
		}
		it = it->second.empty() ? checkpoints.erase(it) : std::next(it);
	}
}
