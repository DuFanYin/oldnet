// Checkpoints: a request recomputed goes on from a step every shard has a checkpoint of, not from the empty
// state. Three definitions and six rules (docs/protocol.md); this file is the node's side of them, the client's
// (C3, C5) is in client.cpp. Where the code does less than a rule, a line that begins "Not yet" says so.
//
// D1 The checkpoint X(q, i): shard q's state after step i, with the tokens of the steps up to i that the node
//    taking it has (on stage 0 and the last stage the generated tokens; on the others usually none). Values
//    are fixed (a value's name decides its bits), so it does not depend on the attempt it was taken in. Taken at
//    the prompt's last step and every Settings::checkpoint_every generated tokens after it, on every shard alike.
// D2 The givers of shard q's checkpoints: the nodes on q and those whose storage holds q by the layout. A
//    shard's nodes all gone is what makes a recomputation needed, so the checkpoint has to leave the shard.
//    One definition (Layout::gives_checkpoint; a shard fetched since does not count): pulled from the
//    givers the directory has; pushed to those off q; kept by a node while it is one; counted by the client
//    only on them.
// D3 On its way: a node that gives a checkpoint to a node (reads it, sends it) does not give it to that node
//    again before it should be there, nor says it is not here: it answers with its record and no names.
//    Not yet one way with values: a value on its way is said to be coming (NAME_COMING, with for how long more,
//    by the node's link up), a checkpoint answered with the record alone.
//
// C1 Take and keep: a node on q that has done a checkpoint step, its state usable, takes a snapshot and keeps
//    it, unless the step is older than the common checkpoint it heard; the shard's pusher sends it to the
//    givers off the shard (one lost on the way is one copy less: a matter of budget). A node keeps one sent
//    to it while it is a giver of q, unless it is older than the common checkpoint it heard.
// C2 Tell: in answer to a client's poll, the checkpoints it holds of the polled request, with its record.
// C3 The common checkpoint: the client's, told in its polls (client.cpp). A node takes it from a poll of its
//    attempt only, and only a greater one; taking a greater attempt sets it to that attempt's start.
// C4 Drop: those older than the common checkpoint heard; a request's when its client has every token (POLL_DONE:
//    the request is over, NodeProtocol::over) or when it expires; those of a request the node does not know,
//    expire_s after they were put; one that cannot be read; those of a shard it leaves and does not store by
//    the layout, as it is no longer a giver of it. A storage wiped holds none when the node starts (the
//    simulation's wipe; its incarnation is learnt again from the others, record.cpp).
// C5 The start: the client's (client.cpp); the attempt carries it (make_attempt).
// C6 Get: a node without a usable state takes its own latest checkpoint of its shard from the attempt's start
//    up to the last stage's step or the checkpoint it would pull, the farther (so does one whose state cannot
//    go on or is far behind, when the checkpoint is farther on); lacking one, it pulls the checkpoint of the
//    attempt's start or of the common checkpoint it heard, the later, from the givers (a push may have been
//    lost: a node must not depend on it). Meanwhile its record says its state usable. When every giver that is
//    there has said it has not, the checkpoint is at a dead end: its record says unusable, and the client
//    recomputes again. A checkpoint is read off the node's loop and taken when read if it is still the one.
#include <algorithm>

#include "protocol/node.h"

// ---- D1 the checkpoint

// D1: a checkpoint is taken after the prompt's last step and every checkpoint_every generated tokens after it; not
// after the request's last step (nothing comes after it)
bool NodeProtocol::checkpoint_step(const RequestState &c, int32_t i) const
{
	if (set.checkpoint_every <= 0 || c.known.M < 1 || i < c.known.M - 1 || i >= c.known.last)
		return false;
	return (i - (c.known.M - 1)) % set.checkpoint_every == 0;
}

// ---- D2 the givers

// D2: whom a checkpoint of shard q is pulled from, and who must have said it has not for a dead end: the givers
// the directory has (Layout::gives_checkpoint): the nodes it has on q, and the layout's storers of q
std::vector<int> NodeProtocol::checkpoint_givers(int32_t q) const
{
	return directory.checkpoint_holders(q);
}

// D2: whether this node keeps a checkpoint of shard q sent to it: while it is a giver of q (on q, or storing
// q by the layout; a shard it fetched since does not count, no node pulls its checkpoints from it)
bool NodeProtocol::keeps_checkpoints_of(int32_t q) const
{
	return lay.gives_checkpoint(id, shard, q);
}

// ---- D3 on its way

// D3: a checkpoint pulled that this node has goes later: read off the loop, once for every node that pulls it
// meanwhile, and sent the way the pull came; one given to the same node a while ago is still on its way,
// and is neither read nor sent again. False: it is not here.
bool NodeProtocol::give_checkpoint(const RequestState &c, const Name &n, int src)
{
	auto it = checkpoints.find(c.id);
	if (it == checkpoints.end() || !it->second.count({ n.at, n.step }))
		return false;
	auto g = checkpoints_given.find(std::make_tuple(c.id, n.at, n.step, src));
	if (g == checkpoints_given.end() || now >= g->second)
		read_checkpoint(c.id, n.at, n.step).to.insert({ src, via });
	return true;
}

// D3: a checkpoint read from the storage off the loop, once for whoever asks while it is read
NodeProtocol::Reading &NodeProtocol::read_checkpoint(uint32_t req_id_, int32_t q, int32_t step)
{
	auto [it, fresh] = reading.try_emplace({ req_id_, q, step });
	if (fresh)
		store.checkpoint_read(req_id_, q, step);
	return it->second;
}

// D3, C6: read: sent to each node that pulled it meanwhile, the way its pull came (as an answer given at once:
// through the node that passed the pull on), and started from if it is still the one this node would start
// from. C4: one that could not be read, or that is not whole, is forgotten (a pull of it is then told it is not
// here): kept, it would be started from and pulled again and again, and the node's record would say its state
// usable all along.
void NodeProtocol::checkpoint_read_done(uint64_t t, uint32_t req_id_, int32_t q, int32_t step, bool ok, std::vector<char> &&data)
{
	now = t;
	auto r = reading.find({ req_id_, q, step });
	if (r == reading.end())
		return;
	const Reading rd = std::move(r->second);
	reading.erase(r);
	if (!ok || !snapshot_whole(data)) {
		logf("request %u: its checkpoint of shard %d at step %d cannot be read%s", req_id_, q, step, ok ? " whole" : "");
		forget_checkpoint(req_id_, q, step);
		return;
	}
	auto it = requests.find(req_id_);
	if (it == requests.end())
		return;
	RequestState &c = it->second;
	for (const auto &[src, through] : rd.to) {
		Msg a = msg(K_CHECKPOINT, c.id, c.attempt);
		a.h.to = q;
		a.h.step = (uint32_t)step;
		a.data = data;
		counts.checkpoints_answered++;
		counts.checkpoints_answered_bytes += a.data.size();
		answer_via(src, through, std::move(a), true);
		checkpoints_given[{ c.id, q, step, src }] = up_free + lay.ns(set.wait_in_ms);
	}
	if (rd.start && q == shard && own_checkpoint(c) == step)
		restore_checkpoint(c, step, data, -1);
}

// ---- C1 take and keep

// C1: the checkpoints the storage holds when the process starts (they outlive it), with when they were put
void NodeProtocol::held_checkpoints(const std::vector<CheckpointHeld> &held)
{
	for (const CheckpointHeld &s : held)
		checkpoints[s.req_id][{ s.shard, s.step }] = s.t;
}

// C1: a step done: at a checkpoint step, its state usable and the step not older than the common checkpoint,
// the snapshot taken next (between steps) is the checkpoint of it
void NodeProtocol::take_checkpoint(RequestState &c, int32_t step)
{
	if (checkpoint_step(c, step) && step >= c.checkpoints.common && usable(c))
		c.checkpoints.taking = step;
}

// C1: the snapshot for a checkpoint is in: kept here, and sent by the shard's pusher of its output (push.cpp) to the
// nodes off the shard
// that store it by the layout (each its own copy, the storage takes the checkpoint itself)
void NodeProtocol::checkpoint_ready(RequestState &c, std::vector<char> &&blob)
{
	std::vector<char> data = pack_snapshot(state_of(c, c.state.done, std::move(blob)));
	if (set.pushers > 0 && pushes_by_record(c, id, true)) {
		Msg m = msg(K_CHECKPOINT, c.id, c.attempt);
		m.h.to = shard;
		m.h.step = (uint32_t)c.state.done;
		for (int n : directory.storers_off(shard)) {
			counts.checkpoints_pushed++;
			counts.checkpoints_pushed_bytes += data.size();
			Msg x = m;
			x.data = data;
			to(n, std::move(x), true);
		}
	}
	keep_checkpoint(c.id, shard, c.state.done, std::move(data));
}

// C1: into the storage, which may refuse it (checkpoints_unwritten_max): then it is not kept, nor said (C2)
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

// C1, C6: a checkpoint came: pushed to this node as one that stores the shard, or the answer to its pull. Kept
// while this node keeps the shard's and it is not older than the common checkpoint (the storage takes its data,
// unless the node starts from it); started from when it is the one pulled
void NodeProtocol::checkpoint_msg(RequestState &c, Msg &m)
{
	const int32_t q = m.h.to, step = (int32_t)m.h.step;
	if (q < 0 || q >= lay.S || step < 0)
		return;
	const bool restore = fetching(c) && q == shard && step == fetch_step(c);
	if (step >= c.checkpoints.common && keeps_checkpoints_of(q)) {
		if (restore)
			keep_checkpoint(c.id, q, step, m.data);
		else
			keep_checkpoint(c.id, q, step, std::move(m.data));
	}
	if (restore)
		restore_checkpoint(c, step, m.data, m.h.src);
}

// ---- C2 tell

// C2: the checkpoints it holds of a request, said in answer to its client's poll (that request's only; one its
// storage has not written yet too)
std::vector<CheckpointSaid> NodeProtocol::checkpoints_said(uint32_t req_id_) const
{
	std::vector<CheckpointSaid> out;
	auto it = checkpoints.find(req_id_);
	if (it != checkpoints.end())
		for (const auto &[qs, t] : it->second)
			out.push_back(CheckpointSaid{ req_id_, qs.first, qs.second });
	return out;
}

// ---- C3 the common checkpoint

// C3: a client's poll tells its common checkpoint: taken from a poll of this attempt only (a poll of an older
// attempt is late, its common checkpoint is not this attempt's), and only a greater one; the older go (C4)
void NodeProtocol::common_heard(RequestState &c, uint64_t attempt, int32_t common)
{
	if (attempt == c.attempt && common > c.checkpoints.common) {
		c.checkpoints.common = common;
		drop_checkpoints(c.id, c.checkpoints.common);
	}
}

// ---- C4 drop

// C4: one checkpoint, here and in the storage
void NodeProtocol::forget_checkpoint(uint32_t req_id_, int32_t q, int32_t step)
{
	auto it = checkpoints.find(req_id_);
	if (it == checkpoints.end() || !it->second.erase({ q, step }))
		return;
	store.checkpoint_drop(req_id_, q, step);
	if (it->second.empty())
		checkpoints.erase(it);
}

// C4: a request's checkpoints of steps before `below`, of every shard (INT32_MAX: all of them)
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

// C4: the checkpoints of shard q, of every request, once this node is no longer a giver of q (it left q and
// does not store it by the layout: move_to). One being read still goes, when read, to the nodes that pulled it
// meanwhile.
void NodeProtocol::drop_shard_checkpoints(int32_t q)
{
	for (auto it = checkpoints.begin(); it != checkpoints.end();) {
		for (auto s = it->second.begin(); s != it->second.end();) {
			if (s->first.first == q) {
				store.checkpoint_drop(it->first, q, s->first.second);
				s = it->second.erase(s);
			} else
				++s;
		}
		it = it->second.empty() ? checkpoints.erase(it) : std::next(it);
	}
}

// C4: checkpoints of a request that has gone, or that this node does not know (it restarted), go after
// Settings::expire_s from when they were put. D3: those given are no longer on their way when they should be there.
void NodeProtocol::expire_checkpoints()
{
	for (auto it = checkpoints_given.begin(); it != checkpoints_given.end();)
		it = now >= it->second ? checkpoints_given.erase(it) : std::next(it);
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

// ---- C6 get

// C6: a node without a state pulls the checkpoint the attempt starts from, or the common checkpoint (fetch_step),
// unless it is its own (being read)
bool NodeProtocol::pulls_checkpoint(const RequestState &c) const
{
	return fetching(c) && own_checkpoint(c) != fetch_step(c);
}

// C6: the step of its own checkpoint this node would start the request from now (NO_STATE: none)
int32_t NodeProtocol::own_checkpoint(const RequestState &c) const
{
	if (!ready || (c.state.held && !(c.wait.stuck || behind(c))) || c.computing.on)
		return NO_STATE;
	auto it = checkpoints.find(c.id);
	if (it == checkpoints.end())
		return NO_STATE;
	const int32_t s = attempt_start(c.attempt), hi = std::max({ s, top(c), fetch_step(c) });
	int32_t best = NO_STATE;
	for (const auto &[k, t] : it->second)
		if (k.first == shard && k.second >= s && k.second <= hi)
			best = std::max(best, k.second);
	return c.state.held && best <= c.state.done ? NO_STATE : best;
}

// C6: a node without a state takes its own latest checkpoint of its shard from the attempt's start up to the last
// stage's step or the checkpoint it would pull (at an attempt's start: the checkpoint the attempt starts from); so
// does one whose state cannot go on or is far behind, when the checkpoint is farther on (as it takes a snapshot).
// It is read from the storage off the loop, and taken when read if it is still the one (its state, the
// attempt, its shard can change meanwhile).
void NodeProtocol::from_checkpoint(RequestState &c)
{
	const int32_t best = own_checkpoint(c);
	if (best != NO_STATE)
		read_checkpoint(c.id, shard, best).start = true;
}

// C6: the request's state is the checkpoint's, its own (from < 0) or one node `from` sent, which it keeps (C1: a
// node on the shard keeps its checkpoints)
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

// C6, and whom it is asked of (ask_order, as a value's pieces are pulled): of the givers there that have not said
// they have not it, the best first (on the shard, where it was taken; near; not pushing the shard's output; by
// number), and at each pull one more, those asked before again (a pull or its answer may be lost); a giver's "not
// here" has the next one asked at once (record.cpp). One copy comes, not one from every giver, unless the first says
// nothing for a pull's gap (its storage slow, its process stopped). None there that has not said: every giver.
std::vector<int> NodeProtocol::checkpoint_asked(RequestState &c, const Name &n)
{
	const std::vector<int> givers = checkpoint_givers(n.at);
	auto no = c.wait.no.find(n);
	std::vector<int> can;
	for (int x : givers) {
		if (x == id || x >= lay.N || !there(x))
			continue;
		if (no != c.wait.no.end()) {
			auto a = no->second.find(x);
			if (a != no->second.end() && a->second != HAS && a->second != COMING)
				continue;
		}
		can.push_back(x);
	}
	if (can.empty())
		return givers;
	RequestState::Wait::From &f = c.wait.from[n];
	const std::vector<int> order = ask_order(std::move(can), [&](int x) { return directory[x].shard == n.at ? 1 : 0; },
						 [&](int x) { return pushes_by_record(c, x, true); });
	std::vector<int> out;
	bool one_more = false;
	for (int x : order)
		if (f.tried.count(x))
			out.push_back(x);
		else if (!one_more) {
			one_more = true;
			f.tried.insert(x);
			out.push_back(x);
		}
	return out;
}

// C6: the checkpoint pulled is at a dead end: every giver that is there has said it has not (one that has it and
// sends it later answers with no names: not a "no", D3)
bool NodeProtocol::checkpoint_dead_end(const RequestState &c, const Name &n) const
{
	auto it = c.wait.no.find(n);
	if (it == c.wait.no.end())
		return false;
	for (int x : checkpoint_givers(n.at))
		if (x < lay.N && there(x) && !it->second.count(x))
			return false;
	return true;
}
