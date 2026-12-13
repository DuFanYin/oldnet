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
// D3 On its way: a checkpoint goes in pieces as a value does, behind everything else its node sends: its pieces
//    leave only when the node's link up is free, as it reckons. A node giving one to a node (reading it, its pieces
//    waiting or not yet off its link up) does not give it to that node again meanwhile, nor says it is not here: it
//    says it is coming, and for how long more (NAME_COMING), as of a value.
//
// C1 Take and keep: a node on q that has done a checkpoint step, its state usable, takes a snapshot and keeps
//    it, unless the step is older than the drop line (C4); the shard's pusher sends it, in pieces, to the storers
//    off the shard. A node keeps every checkpoint it is sent or pulls (without holders_give: while it is a giver
//    of its shard), unless it is older than the drop line; it pulls the pieces it lost from the node they came
//    from (one it cannot have of that node is one copy less: a matter of budget). The storage may refuse one;
//    one it has not written yet is lost with the process.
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
//    holders one at a time, what is missing of it pulled by piece from the holder it came from; when every holder
//    that is there has said it has not, the step is at a dead end, and the next farthest is taken (one whose
//    holders all said so is not taken again until another is known). When there is nothing to take, its record
//    says unusable. A checkpoint is read off the node's loop and taken when read if it is still the one; a pulled
//    one is taken when it comes if it is still the one.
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

// D3: a checkpoint pulled that this node has goes later, in pieces as a value goes (pieces.h): those the pull
// wants by piece (WANT_THESE), else all of them (a checkpoint is asked of one giver at a time, C6: the question
// is answered with it), behind what else this node sends; the way the pull came. Its bytes are read off the loop,
// once for every node that pulls it meanwhile; given lately, they are still here (given), for the pieces pulled
// again. One on its way to the node that pulls (being read, its pieces waiting for this node's link up or not yet
// off it) is neither read nor sent again: the answer says it is coming (NAME_COMING), as of a value. False: it is
// not here.
bool NodeProtocol::give_checkpoint(const RequestState &c, const Want &w, int src)
{
	const Name &n = w.name;
	auto it = checkpoints.find(c.id);
	if (it == checkpoints.end() || !it->second.count({ n.at, n.step }))
		return false;
	if (!checkpoint_coming({ c.id, n.at, n.step, src })) {
		Want all = w;
		if (all.how != WANT_THESE)
			all.how = WANT_ALL;
		auto g = given.find({ c.id, n.at, n.step });
		if (g != given.end()) {
			answer_checkpoint(c, n.at, n.step, src, via, *g->second, all);
			pace();
		} else
			read_checkpoint(c.id, n.at, n.step).to.emplace(std::make_pair(src, via), std::move(all));
	}
	return true;
}

// D3: what node src wants of checkpoint X(q, step), its bytes `data`, the way its pull came (through)
void NodeProtocol::answer_checkpoint(const RequestState &c, int32_t q, int32_t step, int src, int through, const std::vector<char> &data,
				     const Want &w)
{
	Msg a = msg(K_CHECKPOINT, c.id, c.attempt);
	set_name(a.h, Name{ V_CHECKPOINT, 0, q, step });
	a.data = data;
	const bool these = w.how == WANT_THESE;
	const size_t bytes = send_checkpoint({ c.id, q, step, src }, through, a, these ? &w : nullptr, false);
	counts.checkpoints_answered++;
	counts.checkpoints_answered_bytes += bytes;
	if (these) {	// by piece
		counts.repaired += pieces_in(bytes, (size_t)set.datagram_max);
		counts.repaired_bytes += bytes;
	}
}

// D3: a checkpoint read from the storage off the loop, once for whoever asks while it is read
NodeProtocol::Reading &NodeProtocol::read_checkpoint(uint32_t req_id_, int32_t q, int32_t step)
{
	auto [it, fresh] = reading.try_emplace({ req_id_, q, step });
	if (fresh)
		store.checkpoint_read(req_id_, q, step);
	return it->second;
}

// D3, C6: read: sent to each node that pulled it meanwhile, the pieces it wants, the way its pull came (as an
// answer given at once: through the node that passed the pull on), and started from if it is still the one this
// node would start from. C4: one that could not be read, or that is not whole, is forgotten (a pull of it is then
// told it is not here): kept, it would be started from and pulled again and again, and the node's record would
// say its state usable all along.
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
	if (!rd.to.empty()) {
		given[{ c.id, q, step }] = std::make_shared<const std::vector<char>>(data);
		for (const auto &[k, w] : rd.to)
			answer_checkpoint(c, q, step, k.first, k.second, data, w);
		pace();
	}
	if (rd.start && q == shard) {
		const Source b = best_source(c);
		if (b.own && b.step == step)
			restore_checkpoint(c, step, data, -1);
	}
}

// D3: a checkpoint to node x (g), after everything that waits for this node's link up: its pieces (those w wants;
// all without w) straight to x; whole and reliably through the node a pull came through (as any answer given at
// once goes, relay.cpp); an answer also through others, whole, when x is not heard directly (relay_heard). Queued
// only: the caller paces them (pace) once it has queued all it sends. Returns the bytes of data sent.
size_t NodeProtocol::send_checkpoint(const Giving &g, int through, const Msg &m, const Want *w, bool push)
{
	const int x = std::get<3>(g);
	Going &o = going[g];
	size_t bytes = 0;
	auto add = [&](int dst, Msg &&a, bool reliable) {
		bytes += a.h.type == K_RELAY ? m.data.size() : a.data.size();
		later.push_back(Later{ g, dst, std::move(a), reliable });
		o.waiting++;
	};
	if (!push && through >= 0 && through != x && set.relay)
		add(through, relay_wrap(msg(K_RELAY), x, m), true);
	else {
		if (!push && set.relay_heard && relay_due_to(x))
			for (int r : relays(x, set.relays))
				add(r, relay_wrap(msg(K_RELAY), x, m), true);
		std::vector<Msg> ps = pieces_of(Msg(m), (size_t)set.datagram_max, w);
		if (ps.empty() && !w)	// more pieces than a value can have: whole
			add(x, Msg(m), true);
		for (Msg &p : ps)
			add(x, std::move(p), false);
	}
	return bytes;
}

// D3: what waits for this node's link up goes once the link is free, as this node reckons it (all else it sent has
// left it), a millisecond of it at a time: a value made meanwhile waits behind that much at most. The protocol
// paces it, not the network (a second queue, a socket's priority), so that it goes alike in the simulation and the
// runtime, by the same reckoning that says what is on its way (in_flight). It asks to be woken when the link
// is free again (Net::wake_at), and goes on at its ticks too.
void NodeProtocol::pace()
{
	if (!later.empty() && up_free <= now) {
		const uint64_t end = now + lay.ns(1);
		uint64_t t = now;
		while (!later.empty() && t < end) {
			const int dst = later.front().dst;
			if (later.front().reliable) {
				Later a = std::move(later.front());
				later.pop_front();
				t += link_ns(a.m.data.size());
				to(dst, std::move(a.m), true);
				Going &o = going[a.g];
				o.waiting--;
				o.until = up_free;
				continue;
			}
			std::vector<Msg> ps;	// to one node, at once: the network may take them together
			std::vector<Giving> gs;
			while (!later.empty() && t < end && later.front().dst == dst && !later.front().reliable) {
				t += link_ns(later.front().m.data.size());
				ps.push_back(std::move(later.front().m));
				gs.push_back(later.front().g);
				later.pop_front();
			}
			send_these(dst, std::move(ps));
			for (const Giving &g : gs) {
				Going &o = going[g];
				o.waiting--;
				o.until = up_free;
			}
		}
	}
	if (!later.empty() && (wake <= now || up_free < wake)) {
		wake = std::max(up_free, now + 1);
		net.wake_at(wake);
	}
}

void NodeProtocol::link_free(uint64_t t)
{
	now = t;
	wake = 0;
	if (started)
		pace();
}

// D3: a checkpoint on its way to node x (g): being read for it, its datagrams waiting for this node's link up, or
// not yet off it
bool NodeProtocol::checkpoint_coming(const Giving &g) const
{
	const auto &[r, q, step, x] = g;
	auto rd = reading.find({ r, q, step });
	if (rd != reading.end())
		for (const auto &[k, w] : rd->second.to)
			if (k.first == x)
				return true;
	auto it = going.find(g);
	return it != going.end() && (it->second.waiting > 0 || now < it->second.until);
}

// D3: when it will have left this node's link up, as it reckons now (being read: as if it were read now, behind
// all that waits)
uint64_t NodeProtocol::checkpoint_until(const Giving &g) const
{
	uint64_t t = std::max(up_free, now), last = 0;
	for (const Later &l : later) {
		t += link_ns(l.m.data.size());
		if (l.g == g)
			last = t;
	}
	auto it = going.find(g);
	if (it != going.end() && it->second.waiting > 0)
		return last;
	const auto &[r, q, step, x] = g;
	if (reading.count({ r, q, step }))
		return t;
	return it != going.end() ? it->second.until : now;
}

// C4: what waits to go of a request's checkpoints older than `below` goes no more (they are dropped)
void NodeProtocol::unsend(uint32_t req_id_, int32_t below)
{
	std::erase_if(later, [&](const Later &l) {
		if (std::get<0>(l.g) != req_id_ || std::get<2>(l.g) >= below)
			return false;
		going[l.g].waiting--;
		return true;
	});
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
// nodes off the shard that store it by the layout (each its own copy, the storage takes the checkpoint itself), in
// pieces, behind everything else this node sends (D3)
void NodeProtocol::checkpoint_ready(RequestState &c, std::vector<char> &&blob)
{
	std::vector<char> data = pack_snapshot(state_of(c, c.state.done, std::move(blob)));
	if (set.pushers > 0 && pushes_by_record(c, id, true)) {
		Msg m = msg(K_CHECKPOINT, c.id, c.attempt);
		set_name(m.h, Name{ V_CHECKPOINT, 0, shard, c.state.done });
		m.data = data;
		given[{ c.id, shard, c.state.done }] = std::make_shared<const std::vector<char>>(data);	// for the pieces lost
		for (int n : directory.storers_off(shard)) {
			counts.checkpoints_pushed++;
			counts.checkpoints_pushed_bytes += send_checkpoint({ c.id, shard, c.state.done, n }, -1, m, nullptr, true);
		}
		pace();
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

// C1: whether this node would keep checkpoint X(q, step) of the request, were it sent it: it keeps shard q's
// checkpoints (keeps_checkpoints_of), the checkpoint is not older than the drop line (C4), and it has it not
bool NodeProtocol::keeps_checkpoint(const RequestState &c, int32_t q, int32_t step) const
{
	auto held = checkpoints.find(c.id);
	return step >= drop_line(c) && keeps_checkpoints_of(q) && (held == checkpoints.end() || !held->second.count({ q, step }));
}

// C1, C6: a checkpoint came, or a piece of one: pushed to this node as a storer of the shard, or the answer to its
// pull. Kept while this node keeps the shard's and it is not older than the drop line (the storage takes its data,
// unless the node starts from it); started from when it is the one pulled. Its pieces are put together as a value's
// are (piece_in), of one node's copy: the bytes of two nodes' copies of a checkpoint may differ (the tokens each
// had, D1). What is missing of it is pulled from that node (checkpoint_pieces).
void NodeProtocol::checkpoint_msg(RequestState &c, Msg &m)
{
	const int32_t q = m.h.to, step = (int32_t)m.h.step;
	if (q < 0 || q >= lay.S || step < 0)
		return;
	const Source b = best_source(c);
	const bool restore = fetching(c) && q == shard && !b.own && step == b.step;
	const bool keep = keeps_checkpoint(c, q, step);
	if (!restore && !keep) {	// what came of it goes
		c.kept.coming.erase(Name{ V_CHECKPOINT, 0, q, step });
		return;
	}
	if (!piece_in(c, Name{ V_CHECKPOINT, 0, q, step }, m))
		return;
	if (keep) {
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

// C4: a request's checkpoints of steps before `below`, of every shard (INT32_MAX: all of them); what of them is
// coming in pieces, or waits to be sent (D3)
void NodeProtocol::drop_checkpoints(uint32_t req_id_, int32_t below)
{
	if (auto r = requests.find(req_id_); r != requests.end())
		std::erase_if(r->second.kept.coming, [&](const auto &k) { return k.first.kind == V_CHECKPOINT && k.first.step < below; });
	unsend(req_id_, below);
	std::erase_if(given, [&](const auto &g) { return std::get<0>(g.first) == req_id_ && std::get<2>(g.first) < below; });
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
// Settings::expire_s from when they were put. D3: those given are no longer on their way once they have left the
// link up; their bytes stay wait_in_ms more, for the pieces pulled again.
void NodeProtocol::expire_checkpoints()
{
	const uint64_t after = lay.ns(set.wait_in_ms);
	std::set<std::tuple<uint32_t, int32_t, int32_t>> still;	// given lately: their bytes stay
	for (const auto &[g, o] : going)
		if (o.waiting > 0 || now < o.until + after)
			still.insert({ std::get<0>(g), std::get<1>(g), std::get<2>(g) });
	std::erase_if(given, [&](const auto &g) { return !still.count(g.first); });
	std::erase_if(going, [&](const auto &g) { return g.second.waiting <= 0 && now >= g.second.until + after; });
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
// they have not it, the best first (one that said it is on its way, or that its client told of: it said it has it;
// on the shard; near; not pushing the shard's output; by number), and one more once none of those asked before is
// waited for (its answer overdue twice in a row: the first time it is asked once more, as a value's node is; or a
// poll period since it answered without saying it has not), those asked before again as they are due (ask_due); a
// holder's "not here" has the next one asked at once (record.cpp). One copy comes, not one from every holder: no
// more is asked while one there says it is on its way (D3), and one more only when the first says nothing in that
// time (its storage slow, its process stopped, its link down, or busier than its last answer showed). None there
// that has not said: every holder.
std::vector<int> NodeProtocol::checkpoint_asked(RequestState &c, const Name &n)
{
	const std::vector<int> holders = checkpoint_holders(c, n);
	auto no = c.wait.no.find(n);
	auto said = [&](int x) {
		if (no == c.wait.no.end())
			return 0;
		auto a = no->second.find(x);
		return a == no->second.end() ? 0 : a->second == HAS || a->second == COMING ? 2 : 1;
	};
	std::vector<int> can;
	bool coming = false;
	for (int x : holders) {
		if (x == id || x >= lay.N || !there(x) || said(x) == 1)
			continue;
		can.push_back(x);
		coming = coming || said(x) == 2;
	}
	if (can.empty())
		return holders;
	RequestState::Wait::From &f = c.wait.from[n];
	auto t = c.checkpoints.told.find(n.step);
	auto told = [&](int x) { return set.holders_give && t != c.checkpoints.told.end() && std::find(t->second.begin(), t->second.end(), x) != t->second.end(); };
	const std::vector<int> order = ask_order(std::move(can), name_key(n), [&](int x) { return said(x) == 2 || told(x) ? 2 : directory[x].shard == n.at ? 1 : 0; },
						 [&](int x) { return pushes_by_record(c, x, true); });
	std::vector<int> out;
	auto waited_for = [&](int x) {	// asked, and not yet late twice in a row (a pull or its answer lost: once more first)
		auto a = c.wait.asked.find(x);
		return !ask_due(c, x) || (c.wait.pulled_at.count(x) && (a == c.wait.asked.end() || a->second.unanswered == 0));
	};
	bool one_more = coming || std::any_of(order.begin(), order.end(), [&](int x) { return f.tried.count(x) && waited_for(x); });
	for (int x : order)
		if (f.tried.count(x) || said(x) == 2)
			out.push_back(x);
		else if (!one_more) {
			one_more = true;
			f.tried.insert(x);
			out.push_back(x);
		}
	return out;
}

// C6: the checkpoint pulled is at a dead end: every holder that is there has said it has not (one that has it and
// sends it later says it is on its way: not a "no", D3; one whose pieces of it are here is not asked whether it has it)
bool NodeProtocol::checkpoint_dead_end(const RequestState &c, const Name &n) const
{
	auto it = c.wait.no.find(n);
	if (it == c.wait.no.end())
		return false;
	auto k = c.kept.coming.find(n);
	for (int x : checkpoint_holders(c, n)) {
		if (x >= lay.N || !there(x))
			continue;
		auto a = it->second.find(x);
		if (a == it->second.end() || a->second == HAS || a->second == COMING ||
		    (k != c.kept.coming.end() && k->second.from.count(x)))
			return false;
	}
	return true;
}

// C6, C1: what is missing of a checkpoint partly in, pulled by piece (WANT_THESE) from the node its pieces came from
// (its copy: another node's may not be of the same bytes, D1), as a value's are (pull_pieces): those known lost at
// once, the rest once the link is quiet. Pulled again after quiet_ms and as long as that node's last answer took,
// when it answered the last pull or sent pieces since; after wait_in_ms when it did neither (it may be busy, or what
// crosses the network before its answer long: each pull that comes once the pieces have left it has them sent
// again). An answer slow to come is no reason to drop what came. Of a node that is gone, or has said it has not
// it, or has neither answered a pull nor sent a piece missing for gone_ms (gone, to this node), no more: what came
// of it goes, and a checkpoint waited for is pulled again (C6); one pushed to this node is one copy less. One it
// takes no more (it has it, or no longer pulls or keeps it): what came of it goes.
void NodeProtocol::checkpoint_pieces(RequestState &c, const Name &n, bool quiet_link, std::map<int, std::vector<Want>> &by)
{
	auto k = c.kept.coming.find(n);
	if (k == c.kept.coming.end() || k->second.from.empty())
		return;
	const int src = k->second.from.begin()->first;
	auto no = c.wait.no.find(n);
	Answer said = (Answer)0;
	if (no != c.wait.no.end())
		if (auto a = no->second.find(src); a != no->second.end())
			said = a->second;
	auto drop = [&] {
		c.kept.coming.erase(k);
		c.wait.from.erase(n);
	};
	const Source b = best_source(c);
	const bool taken = (fetching(c) && n.at == shard && !b.own && n.step == b.step) || keeps_checkpoint(c, n.at, n.step);
	if (!taken || !there(src) || (said && said != HAS && said != COMING)) {
		drop();
		return;
	}
	if (!quiet_link && !k->second.lost())
		return;
	const int missing = k->second.missing;
	RequestState::Wait::From &f = c.wait.from[n];
	if (f.node < 0)
		f.heard = now;
	else {
		const bool answered = said || missing < f.missing;	// since the last pull
		auto in = c.wait.answered_in.find(f.node);
		if (now - f.t < lay.ns(answered ? set.quiet_ms : set.wait_in_ms) + (in != c.wait.answered_in.end() ? in->second : 0))
			return;
		if (answered)
			f.heard = now;
		else if (now - f.heard >= lay.ns(set.gone_ms)) {
			drop();
			return;
		}
	}
	if (no != c.wait.no.end())	// what it says now
		no->second.erase(src);
	f.node = src;
	f.t = now;
	f.missing = missing;
	counts.pulled_pieces++;
	by[src].push_back(k->second.want(n, !quiet_link));
}
