// Checkpoints: a request recomputed goes on from a step every shard has a checkpoint of, not from the empty
// state, and a shard whose nodes are all gone goes on from a checkpoint by itself, without a recomputation. Three
// definitions and six rules (docs/protocol.md); this file is the node's side of them, the client's (C2, C3, C5) is
// in client.cpp. Each switch of Settings that leaves a part out is named where its rule is.
//
// D1 The checkpoint X(q, i): shard q's state after step i, with the tokens of the steps up to i that the node
//    taking it has (on stage 0 and the last stage the generated tokens; on the others usually none). Values
//    are fixed (a value's name decides its bits), so it does not depend on the attempt it was taken in. Taken at
//    the prompt's last step and every Settings::checkpoint_every generated tokens after it, on every shard alike.
//    X(q, -1) is the empty state: every node holds it, it has no bytes and is never pulled (empty_checkpoint).
// D2 The holders of X(q, i): the nodes that hold it, whatever shard they are on (holders_give; without it, only
//    the givers: the nodes on q and those whose storage holds q by the layout, Layout::gives_checkpoint). The
//    layout's storers of q are where the shard's pusher sends a copy, so that a checkpoint leaves the shard;
//    once there, a copy is like any other. A checkpoint is pulled from the holders this node knows of: the
//    directory's nodes on q and storers of q, and those its client told it of (holders_give: a holder off the
//    layout is known by the client's telling, C2).
// D3 On its way: a node that gives a checkpoint to a node (reads it, sends it) does not give it to that node
//    again before it should be there, nor says it is not here: it answers with its record and no names.
//
// C1 Take and keep: a node on q that has done a checkpoint step, its state usable, takes a snapshot and keeps
//    it, unless the step is older than the drop line (C4); the shard's pusher sends it to the storers off the
//    shard (one lost on the way is one copy less: a matter of budget). A node keeps every checkpoint it is sent
//    or pulls (without holders_give: while it is a giver of its shard), unless it is older than the drop line.
//    The storage may refuse one; one it has not written yet is lost with the process.
// C2 Tell: in answer to a client's poll, the checkpoints it holds of the polled request, each with whether its
//    storage has written it (said_written: without it, each as written). The client tells a node without a
//    usable state the holders it counts of its shard's checkpoints (holders_give).
// C3 The common checkpoint: the client's, told in its polls with the level below it, the one it told before in
//    the attempt (two_levels). A node takes them from a poll of its attempt only, and only greater ones; taking a
//    greater attempt sets both to that attempt's start.
// C4 Drop: those older than the level below heard (without two_levels: the common checkpoint), of every shard; a
//    request's when its client has every token (POLL_DONE: the request is over, NodeProtocol::over) or when it
//    expires; those of a request the node does not know, expire_s after they were put; one that cannot be read.
//    Not when the node leaves a shard (without holders_give: those of a shard it leaves and does not store by the
//    layout, as it is no longer a giver of it). A storage wiped holds none when the node starts.
// C5 The start: the client's (client.cpp); the attempt carries it (make_attempt).
// C6 Get: a node without a usable state of the request (none, or one that cannot go on: stuck_takes) or far
//    behind takes the farthest state of its shard it can get, from the attempt's start up to the farther of the
//    last stage's step and the common checkpoint it heard: its own checkpoints, the empty state in an attempt
//    from -1, the checkpoint of the attempt's start or of the common checkpoint, and those the client told it
//    holders of; its own at an equal step. One with a state takes only one farther on than it, and one far behind
//    only its own. Meanwhile its record says its state usable, a stuck node's not. A pulled one is asked of its
//    holders one at a time; when every holder that is there has said it has not, the step is at a dead end, and
//    the next farthest is taken (one whose holders all said so is not taken again until another is known). When
//    there is nothing to take, its record says unusable. A checkpoint is read off the node's loop and taken when
//    read if it is still the one; a pulled one is taken when it comes if it is still the one.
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

// ---- D2 the holders

// D2: whom checkpoint n (X(n.at, n.step)) is pulled from, and who must have said it has not for a dead end: the
// nodes the directory has on its shard and the layout's storers of it, and (holders_give) those the client told
// this node of for its own shard
std::vector<int> NodeProtocol::checkpoint_holders(const RequestState &c, const Name &n) const
{
	std::vector<int> out = directory.checkpoint_holders(n.at);
	auto t = c.checkpoints.told.find(n.step);
	if (set.holders_give && n.at == shard && t != c.checkpoints.told.end())
		for (int x : t->second)
			if (std::find(out.begin(), out.end(), x) == out.end())
				out.push_back(x);
	return out;
}

// D2: whether this node keeps a checkpoint of shard q sent to it: any (holders_give), else while it is a giver of
// q (on q, or storing q by the layout; a shard it fetched since does not count)
bool NodeProtocol::keeps_checkpoints_of(int32_t q) const
{
	return set.holders_give || lay.gives_checkpoint(id, shard, q);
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
	if (rd.start && q == shard) {
		const Source b = best_source(c);
		if (b.own && b.step == step)
			restore_checkpoint(c, step, data, -1);
	}
}

// ---- C1 take and keep

// C1: the checkpoints the storage holds when the process starts (they outlive it), with when they were put
void NodeProtocol::held_checkpoints(const std::vector<CheckpointHeld> &held)
{
	for (const CheckpointHeld &s : held)
		checkpoints[s.req_id][{ s.shard, s.step }] = HeldCheckpoint{ s.t, true };
}

// C2: a checkpoint put is written: said so from now on (it outlives the process)
void NodeProtocol::checkpoint_written(uint64_t t, uint32_t req_id_, int32_t q, int32_t step)
{
	now = t;
	auto it = checkpoints.find(req_id_);
	if (it == checkpoints.end())
		return;
	auto k = it->second.find({ q, step });
	if (k != it->second.end())
		k->second.written = true;
}

// C1: a step done: at a checkpoint step, its state usable and the step not older than the drop line (C4), the
// snapshot taken next (between steps) is the checkpoint of it
void NodeProtocol::take_checkpoint(RequestState &c, int32_t step)
{
	if (checkpoint_step(c, step) && step >= drop_line(c) && usable(c))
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
		m[{ q, step }] = HeldCheckpoint{ now, false };
	else
		logf("request %u: shard %d's checkpoint at step %d could not be kept", req_id_, q, step);
	if (m.empty())
		checkpoints.erase(req_id_);
}

// C1, C6: a checkpoint came: pushed to this node as a storer of the shard, or the answer to its pull. Kept
// while this node keeps the shard's and it is not older than the drop line (the storage takes its data, unless
// the node starts from it); started from when it is the one pulled
void NodeProtocol::checkpoint_msg(RequestState &c, Msg &m)
{
	const int32_t q = m.h.to, step = (int32_t)m.h.step;
	if (q < 0 || q >= lay.S || step < 0)
		return;
	const Source b = best_source(c);
	const bool restore = fetching(c) && q == shard && !b.own && step == b.step;
	if (step >= drop_line(c) && keeps_checkpoints_of(q)) {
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
// storage has not written yet too, said as such: said_written)
std::vector<CheckpointSaid> NodeProtocol::checkpoints_said(uint32_t req_id_) const
{
	std::vector<CheckpointSaid> out;
	auto it = checkpoints.find(req_id_);
	if (it != checkpoints.end())
		for (const auto &[qs, h] : it->second)
			out.push_back(CheckpointSaid{ req_id_, qs.first, qs.second, h.written || !set.said_written });
	return out;
}

// ---- C3 the common checkpoint

// C3: a client's poll tells its common checkpoint and the level below it: taken from a poll of this attempt only (a
// poll of an older attempt is late, its common checkpoint is not this attempt's), and only greater ones; those
// older than the drop line go (C4)
void NodeProtocol::common_heard(RequestState &c, uint64_t attempt, int32_t common, int32_t below)
{
	if (attempt != c.attempt)
		return;
	const int32_t line = drop_line(c);
	c.checkpoints.common = std::max(c.checkpoints.common, common);
	c.checkpoints.below = std::max(c.checkpoints.below, std::min(below, c.checkpoints.common));
	if (drop_line(c) > line)
		drop_checkpoints(c.id, drop_line(c));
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
			if (now - s->second.t > life) {
				store.checkpoint_drop(it->first, s->first.first, s->first.second);
				s = it->second.erase(s);
			} else
				++s;
		}
		it = it->second.empty() ? checkpoints.erase(it) : std::next(it);
	}
}

// ---- C6 get

// C6: where this node takes the request's state from now: the farthest of its own checkpoints of its shard, the empty
// state (empty_checkpoint: in an attempt from -1), the checkpoint of the attempt's start or of the common checkpoint,
// and those its client told it holders of (holders_give), from the attempt's start up to the farther of the last
// stage's step and the common checkpoint it heard; its own at an equal step; one found at a dead end left out. A
// node with a usable state takes none; one far behind only its own farther on; one whose state cannot go on
// (stuck_takes: in the middle of a step too) one farther on than it. A state past that bound is ahead of the rest of
// the request: the stage after waits for outputs of the steps it skips, which nobody makes again.
NodeProtocol::Source NodeProtocol::best_source(const RequestState &c) const
{
	Source b;
	const bool stuck = c.state.held && c.wait.stuck;
	if (!ready || (c.state.held && !stuck && !behind(c)) || (c.computing.on && !(stuck && set.stuck_takes)))
		return b;
	const int32_t s = attempt_start(c.attempt), hi = std::max({ s, top(c), c.checkpoints.common });
	const int32_t lo = c.state.held ? std::max(s, c.state.done + 1) : s;
	auto it = checkpoints.find(c.id);
	if (it != checkpoints.end())
		for (const auto &[k, h] : it->second)
			if (k.first == shard && k.second >= lo && k.second <= hi && k.second > b.step)
				b = Source{ k.second, true };
	if (set.empty_checkpoint && lo <= -1 && b.step == NO_STATE)
		b = Source{ -1, true };
	if (c.state.held && !(stuck && set.stuck_takes))	// far behind: its own alone
		return b;
	auto pulled = [&](int32_t t) {
		if (t >= 0 && t >= lo && t <= hi && t > b.step && !dead_checkpoint(c, t))
			b = Source{ t, false };
	};
	pulled(std::max(s, c.checkpoints.common));
	if (set.holders_give)
		for (const auto &[t, x] : c.checkpoints.told)
			pulled(t);
	return b;
}

// C6: it pulls a checkpoint to take: one whose state is not usable (none, or one that cannot go on)
bool NodeProtocol::fetching(const RequestState &c) const
{
	if (!ready || (c.state.held && !c.wait.stuck))
		return false;
	const Source b = best_source(c);
	return b.step != NO_STATE && !b.own;
}

// C6: step's checkpoint of this shard was found at a dead end, and no holder is known that has not said it has not
bool NodeProtocol::dead_checkpoint(const RequestState &c, int32_t step) const
{
	auto d = c.checkpoints.dead.find(step);
	if (d == c.checkpoints.dead.end())
		return false;
	for (int x : checkpoint_holders(c, Name{ V_CHECKPOINT, 0, shard, step }))
		if (x != id && x < lay.N && there(x) && !d->second.count(x))
			return false;
	return true;
}

// C6: its own checkpoint is read from the storage off the loop, and taken when read if it is still the one (its
// state, the attempt, its shard can change meanwhile); the empty state is taken at once
void NodeProtocol::from_checkpoint(RequestState &c)
{
	const Source b = best_source(c);
	if (!b.own)
		return;
	if (b.step < 0)
		take_empty(c);
	else
		read_checkpoint(c.id, shard, b.step).start = true;
}

// C6 (empty_checkpoint): the empty state, in an attempt from -1: the request computed from its first step, as by
// a node that heard of the attempt ready (R6)
void NodeProtocol::take_empty(RequestState &c)
{
	logf("request %u: starts from the empty state", c.id);
	drop_state(c);
	c.state.held = true;
	advance(c);
}

// C6: the request's state is the checkpoint's, its own (from < 0) or one node `from` sent, which it keeps (C1)
void NodeProtocol::restore_checkpoint(RequestState &c, int32_t step, const std::vector<char> &data, int from)
{
	Snapshot s;
	if (!unpack_snapshot(data, s))
		return;
	logf("request %u: starts from %s checkpoint at step %d", c.id, from < 0 ? "its own" : ("node " + std::to_string(from) + "'s").c_str(),
	     step);
	if (from >= 0)
		keep_checkpoint(c.id, shard, step, data);
	take_state(c, step, std::move(s));
}

// C6, and whom it is asked of (ask_order, as a value's pieces are pulled): of the holders there that have not said
// they have not it, the best first (one its client told of: it said it has it; on the shard; near; not pushing the
// shard's output; by number), and at each pull one more, those asked before again (a pull or its answer may be
// lost); a holder's "not here" has the next one asked at once (record.cpp). One copy comes, not one from every
// holder, unless the first says nothing for a pull's gap (its storage slow, its process stopped). None there that
// has not said: every holder.
std::vector<int> NodeProtocol::checkpoint_asked(RequestState &c, const Name &n)
{
	const std::vector<int> holders = checkpoint_holders(c, n);
	auto no = c.wait.no.find(n);
	std::vector<int> can;
	for (int x : holders) {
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
		return holders;
	RequestState::Wait::From &f = c.wait.from[n];
	auto t = c.checkpoints.told.find(n.step);
	auto told = [&](int x) { return set.holders_give && t != c.checkpoints.told.end() && std::find(t->second.begin(), t->second.end(), x) != t->second.end(); };
	const std::vector<int> order = ask_order(std::move(can), [&](int x) { return told(x) ? 2 : directory[x].shard == n.at ? 1 : 0; },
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

// C6: the checkpoint pulled is at a dead end: every holder that is there has said it has not (one that has it and
// sends it later answers with no names: not a "no", D3)
bool NodeProtocol::checkpoint_dead_end(const RequestState &c, const Name &n) const
{
	auto it = c.wait.no.find(n);
	if (it == c.wait.no.end())
		return false;
	for (int x : checkpoint_holders(c, n))
		if (x < lay.N && there(x) && !it->second.count(x))
			return false;
	return true;
}
