// Checkpoints: a request recomputed goes on from a step every shard has a checkpoint of, not from the empty
// state, and a shard whose nodes are all gone goes on from a checkpoint by itself, without a recomputation. Three
// definitions and six rules (docs/protocol.md); this file is the node's side of them, the client's (C2, C3, C5) is
// in client.cpp. Each switch of Settings that leaves a part out is named where its rule is.
//
// D1 The checkpoint X(q, i): shard q's state after step i, with the tokens of the steps up to i that the node
//    taking it has (on stage 0 and the last stage the generated tokens; on the others usually none). Values
//    are fixed (a value's name decides its bits), so it does not depend on the attempt it was taken in. Taken at
//    the prompt's last step and every Settings::checkpoint_every generated tokens after it, on every shard alike,
//    and in the prompt after every chunks_kept chunks (prompt_checkpoints).
//    X(q, -1) is the empty state: every node holds it, it has no bytes and is never pulled (empty_checkpoint).
// D2 The holders of X(q, i): the nodes that hold it, whatever shard they are on (holders_give; without it, only
//    the givers: the nodes on q and those whose storage holds q by the layout, Layout::gives_checkpoint). The
//    layout's storers of q are where the shard's pusher sends a copy, so that a checkpoint leaves the shard;
//    once there, a copy is like any other. A checkpoint is pulled from the holders this node knows of: the
//    directory's nodes on q and storers of q, and those its client told it of (holders_give: a holder off the
//    layout is known by the client's telling, C2).
// D3 On its way: a checkpoint goes in pieces as a value does, behind everything else its node sends: its pieces
//    leave only when the node's link up is free, as it reckons; and at its taker's pace: unasked, its first pieces
//    alone (a millisecond of the link), the taker asking the rest a window at a time, so that what comes to its
//    link down from all its givers together is at most what it takes in a trip and a millisecond (bulk_asks). A
//    node giving one to a node (reading it, its pieces waiting or not yet off its link up) does not give it to that
//    node again meanwhile, nor says it is not here: it says it is coming, and for how long more (NAME_COMING), as
//    of a value; what is asked by piece it sends, but a piece still waiting for that taker it does not queue
//    again: it says those are coming and for how long more, and the taker counts the giver gone only gone_ms
//    after that (Coming::Asked::told). A whole state given (state transfer, steps.cpp) goes the same way, and so
//    does what a node passes on of either (relay.cpp).
//
// C1 Take and keep: a node on q that has done a checkpoint step, its state usable, takes a snapshot and keeps
//    it, unless the step is older than the drop line (C4); the shard's pusher sends it, in pieces, to the storers
//    off the shard, its link serving the copies in the order begun, behind all else it sends, a copy begun when
//    the link has room: of the newest a node could start from were the shard lost (C6's bound as the pusher knows
//    it), else the oldest, past those out or on their way; else the newest to more storers (push_next,
//    push_choose); looked for each tick, so a node that becomes the pusher sends those it holds. A node keeps every
//    checkpoint it is sent or pulls (without holders_give: while it is a giver of its shard), unless it is older
//    than the drop line; of one that comes in pieces it asks the rest of the node they came from, at its own pace
//    (D3; one it cannot have of that node is one copy less: a matter of budget). The storage may refuse one; one it
//    has not written yet is lost with the process.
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
// C6 Get: a node without a usable state of the request (none, or one that cannot go on: stuck_takes) takes the
//    farthest state of its shard it can get, from the attempt's start up to the farther of the last stage's step
//    and the common checkpoint it heard: its own checkpoints, the empty state in an attempt from -1, the
//    checkpoint of the attempt's start or of the common checkpoint, and those the client told it holders of; its
//    own at an equal step. One with a state takes only one farther on than it, and one whose state is usable only
//    its own, between two steps (read from its storage, it saves the steps between). Meanwhile its record says its
//    state usable, a stuck node's not. A pulled one is asked of its
//    holders one at a time, the rest asked by piece of the holder it came from; when every holder
//    that is there has said it has not, the step is at a dead end, and the next farthest is taken (one whose
//    holders all said so is not taken again until another is known). When there is nothing to take, its record
//    says unusable. A checkpoint is read off the node's loop and taken when read if it is still the one; a pulled
//    one is taken when it comes if it is still the one.
#include <algorithm>

#include "protocol/node.h"

// ---- D1 the checkpoint

// D1: a checkpoint is taken after the prompt's last step and every checkpoint_every generated tokens after it; not
// after the request's last step (nothing comes after it). In the prompt (prompt_checkpoints), after every
// chunks_kept chunks: R3 keeps a value until the last stage is chunks_kept chunks past its step, so the newest
// checkpoint at or below the last stage's step has every value of the steps after it still kept (before the first
// one, the empty state has)
bool NodeProtocol::checkpoint_step(const RequestState &c, int32_t i) const
{
	if (set.checkpoint_every <= 0 || c.known.M < 1 || i < 0 || i >= c.known.last)
		return false;
	if (i < c.known.M - 1)
		return set.prompt_checkpoints && (i + 1) % std::max(set.chunks_kept, 1) == 0;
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
// wants by piece (WANT_THESE: a window the taker asks, or those it lost), else its first ones, the rest at the
// taker's pace (a checkpoint is asked of one giver at a time, C6: the question is answered with it), behind what
// else this node sends; the way the pull came. Its bytes are read off the loop, once for every node that pulls it
// meanwhile; given lately, they are still here (given), for the pieces asked. One on its way to the node that
// pulls the whole (being read, its pieces waiting for this node's link up or not yet off it) is neither read nor
// sent again: the answer says it is coming (NAME_COMING), as of a value; so are pieces asked that wait here still for
// that node (waiting: they are not queued again). False: it is not here.
bool NodeProtocol::give_checkpoint(const RequestState &c, const Want &w, int src, bool *waiting)
{
	const Name &n = w.name;
	auto it = checkpoints.find(c.id);
	if (it == checkpoints.end() || !it->second.count({ n.at, n.step }))
		return false;
	if (w.how == WANT_THESE || !given_coming({ c.id, n, src })) {
		Want all = w;
		if (all.how != WANT_THESE)
			all.how = WANT_ALL;
		if (auto g = up.bytes(c.id, n)) {
			answer_checkpoint(c, n.at, n.step, src, via, *g, all, waiting);
			pace();
		} else
			read_checkpoint(c.id, n.at, n.step).to[{ src, via }].push_back(std::move(all));
	}
	return true;
}

// D3: what node src wants of checkpoint X(q, step), its bytes `data`, the way its pull came (through)
void NodeProtocol::answer_checkpoint(const RequestState &c, int32_t q, int32_t step, int src, int through, const std::vector<char> &data,
				     const Want &w, bool *waiting)
{
	Msg a = msg(K_CHECKPOINT, c.id, c.attempt);
	set_name(a.h, Name{ V_CHECKPOINT, 0, q, step });
	const size_t bytes = send_given({ c.id, Name{ V_CHECKPOINT, 0, q, step }, src }, through, a.h, data, w.how == WANT_THESE ? &w : nullptr,
					waiting);
	counts.checkpoints_answered++;
	counts.checkpoints_answered_bytes += bytes;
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
// answer given at once: through the node that passed the pull on), a pusher's copy (C1), and started
// from if it is still the one this node would start from. C4: one that could not be read, or that is not whole,
// is forgotten (a pull of it is then told it is not here): kept, it would be started from and pulled again and
// again, and the node's record would say its state usable all along.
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
	if (!rd.to.empty() || !rd.push.empty()) {
		const Name n{ V_CHECKPOINT, 0, q, step };
		up.keep(c.id, n, std::make_shared<const std::vector<char>>(data));
		for (const auto &[k, ws] : rd.to)
			for (const Want &w : ws)
				answer_checkpoint(c, q, step, k.first, k.second, data, w);
		for (int x : rd.push)
			push_copy(c, n, x, data);
		pace();
	}
	if (rd.start && q == shard) {
		const Source b = best_source(c);
		if (b.own && b.step == step)
			restore_checkpoint(c, step, data, -1);
	}
}

// D3: a checkpoint or a whole state to node x (g), after everything that waits for this node's link up (a pushed
// copy, C1: behind all but the copies begun after it, Uplink::add): its pieces that w wants, or unasked (w none: a
// push, a state given, the answer to a pull of the whole) its first ones, as many as a millisecond of this node's
// link takes (burst_pieces): x asks the rest at its own pace (bulk_asks). Straight to x; each reliably through the
// node a pull came through (as any answer given at once goes, relay.cpp; the node passes them on in its own paced
// lane, relay_msg); an answer also through others when x is not heard directly (relay_heard), but not a pushed copy:
// no one asked for it. Of a message of header h and `data`, only the bytes of the pieces sent copied. A piece w
// wants that waits here still for x is not queued again (waiting: one did): x asked again only because nothing came
// for a while, and is told it is coming (pull_msg). Queued only: the caller paces them (pace) once it has queued all
// it sends. Returns the bytes of data sent.
size_t NodeProtocol::send_given(const Giving &g, int through, const MsgHeader &h, const std::vector<char> &data, const Want *w,
				bool *waiting)
{
	const int x = std::get<2>(g);
	Want left;
	w = up.begin(now, g, (int)pieces_in(data.size(), (size_t)link.datagram_max), w, left, waiting);
	size_t bytes = 0;
	auto add = [&](int dst, Msg &&a, size_t data, bool reliable, int piece) {
		bytes += data;
		up.add(g, dst, std::move(a), reliable, piece);
	};
	auto index = [](const Msg &p) { return p.h.part ? (int)(p.h.part & 0xffff) : -1; };
	Want first;
	if (!w) {
		first.name = std::get<1>(g);
		first.how = WANT_THESE;
		first.count = (uint16_t)std::min<size_t>(pieces_in(data.size(), (size_t)link.datagram_max), 0xffff);
		const int b = std::min<int>(link.burst_pieces(), first.count);
		first.pieces.assign((size_t)(b + 7) / 8, 0);
		for (int i = 0; i < b; i++)
			first.pieces[(size_t)i / 8] |= (uint8_t)(1u << (i % 8));
	}
	auto whole = [&] {
		Msg a;
		a.h = h;
		a.data = data;
		return a;
	};
	std::vector<Msg> ps;
	if (data.size() <= (size_t)link.datagram_max) {		// one datagram, as it is
		ps.push_back(whole());
		ps.back().h.part = 0;
	} else
		ps = pieces_of(h, data, (size_t)link.datagram_max, w ? w : &first);
	if (ps.empty() && !w)	// more pieces than a value can have: whole
		add(x, whole(), data.size(), true, -1);
	auto wrapped = [&](int r) {
		for (const Msg &p : ps)
			add(r, relay_wrap(msg(K_RELAY), x, p), p.data.size(), true, index(p));
	};
	if (through >= 0 && through != x && set.relay)
		wrapped(through);
	else {
		if (!up.pushed(g) && set.relay_heard && relay_due_to(x))	// through one other node too, as a value is
			if (const int r = relay_for(x); r >= 0)
				wrapped(r);
		for (Msg &p : ps) {
			const int i = index(p);
			add(x, std::move(p), p.data.size(), false, i);
		}
	}
	return bytes;
}

// D3: what waits for this node's link up goes once the link is free (Uplink::pace), each as this node sends it; it asks
// to be woken when the link is free again (Net::wake_at), and goes on at its ticks too
void NodeProtocol::pace()
{
	if (const uint64_t w = up.pace(now, [&](int x, Msg &&m) { to(x, std::move(m), true); },
				       [&](int x, std::vector<Msg> &&ps) { send_these(x, std::move(ps)); }))
		net.wake_at(w);
}

// Woken (Net::wake_at): at a decision's time (reached), the node ticks, which sends what waits for its link up too;
// else its link up is free, as it reckons, and what waits for it goes
void NodeProtocol::woken(uint64_t t)
{
	now = t;
	up.woken(t);
	if (!started)
		return;
	if (wake_due && t >= wake_due) {
		wake_due = 0;
		tick(t);
		return;
	}
	pace();
	for (auto &[r, c] : requests)
		push_next(c);
}

// D3: a checkpoint or a whole state on its way to node x (g): being read for it, its datagrams waiting for this
// node's link up, or not yet off it
bool NodeProtocol::given_coming(const Giving &g) const
{
	const auto &[r, n, x] = g;
	auto rd = n.kind == V_CHECKPOINT ? reading.find({ r, n.at, n.step }) : reading.end();
	if (rd != reading.end())
		for (const auto &[k, w] : rd->second.to)
			if (k.first == x)
				return true;
	return up.on_its_way(now, g);
}

// D3: when it will have left this node's link up, as it reckons now (being read: as if it were read now, behind
// all that waits)
uint64_t NodeProtocol::given_until(const Giving &g) const
{
	const auto &[r, n, x] = g;
	return up.until(now, g, n.kind == V_CHECKPOINT && reading.count({ r, n.at, n.step }));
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
// pieces, behind everything else this node sends (D3), the copies in the order begun (push_next)
void NodeProtocol::checkpoint_ready(RequestState &c, std::vector<char> &&blob)
{
	const int32_t step = c.state.done;
	// a node's copy of a checkpoint is the first it keeps: one taken again of the step (its state taken at an
	// earlier one and the step computed again) goes, as it would at the storage, so that the pieces it gives of its
	// copy are all of one (V_CHECKPOINT: what is missing is pulled of the same node)
	if (auto held = checkpoints.find(c.id); held != checkpoints.end() && held->second.count({ shard, step }))
		return;
	std::vector<char> data = pack_snapshot(state_of(c, c.state.done, std::move(blob)));
	const bool pushes = set.pushers > 0 && pushes_here(c, id, true);
	const std::pair<uint32_t, Name> b{ c.id, Name{ V_CHECKPOINT, 0, shard, step } };
	if (pushes)	// its bytes for a copy begun now and the pieces its taker asks
		up.keep(b.first, b.second, std::make_shared<const std::vector<char>>(data));
	keep_checkpoint(c.id, shard, step, std::move(data));
	if (!pushes)
		return;
	push_next(c);
	if (std::none_of(c.checkpoints.copies.begin(), c.checkpoints.copies.end(), [&](const auto &p) { return p.step == step; }))
		up.forget(b.first, b.second);	// read again when its turn comes
}

// C1, D3: a pusher's checkpoints go to the storers off its shard so that one whole copy is out of the shard as soon as
// its link allows, and none waits on a storer that is slow or silent. Its link serves the copies in the order begun,
// behind everything else it sends (Uplink::add): a copy begun later goes only when none begun before it has pieces
// waiting, so the first is as quick as alone (shared, a copy to each of s storers of each of k checkpoints taken
// meanwhile would each have 1/(s k) of what the link has left after the values, and none would be whole until all
// are), and one whose storer asks nothing holds back none of the others (one at a time, it held them all for up to
// gone_ms). A copy begins once none on its way has pieces waiting here (the link has room: it holds the bytes of the
// copies it serves, no more): of the checkpoint push_choose says, to the storer next in its round, its bytes read
// again if they are no longer here. A copy ends once its last piece has left this
// node (the rest its taker asks again, if lost, as of any), or nothing of it was asked for gone_ms after the last of
// it left (its taker gone, or keeping it no more), or it is older than the drop line. Called each tick and whenever
// the link is free, not only when a checkpoint is taken: a node that becomes its shard's pusher (the one before it
// gone) sends those it holds, though it takes none then.
void NodeProtocol::push_next(RequestState &c)
{
	auto &k = c.checkpoints;
	const int32_t line = drop_line(c);
	bool room = true;
	std::erase_if(k.copies, [&](auto &p) {
		const Giving g{ c.id, Name{ V_CHECKPOINT, 0, shard, p.step }, p.to };
		const Uplink::Going *o = up.going_of(g);
		auto rd = reading.find({ c.id, shard, p.step });
		const bool left = o && o->top + 1 >= o->count && o->waiting <= 0;
		const bool waits = (o && o->waiting > 0) || (rd != reading.end() && rd->second.push.count(p.to));
		if (o)
			p.t = std::max({ p.t, o->asked, o->until });
		if (p.step >= line && !left && (waits || now < p.t + ms_ns(set.gone_ms))) {
			room = room && !waits;
			return false;
		}
		if (left)
			k.out = std::max(k.out, p.step);
		up.push_ended(g);
		return true;
	});
	if (!room || !(set.pushers > 0 && pushes_here(c, id, true)))
		return;
	push_choose(c, line);
	if (k.push_left.empty())
		return;
	const int x = k.push_left.front();
	k.push_left.erase(k.push_left.begin());
	const Name n{ V_CHECKPOINT, 0, shard, k.push };
	k.copies.push_back({ k.push, x, now });
	k.push_turn = x;
	up.push_begun({ c.id, n, x });
	counts.checkpoints_pushed++;
	if (auto g = up.bytes(c.id, n)) {
		push_copy(c, n, x, *g);
		pace();
	} else
		read_checkpoint(c.id, shard, n.step).push.insert(x);
}

// C1: the checkpoint whose copies go next, of its shard's this node holds not older than the drop line: the newest a
// node could start from were the shard lost now, past those of which a whole copy has left this node (out) or one
// is on its way. Its bound, C6's as this node knows it: the farthest of the attempt's start, the common checkpoint,
// the last stage's step it knows (top), and the one its own steps show (stage 0 begins step i once the last stage
// has done i - the steps in flight). Else the oldest past them: the next to be of use. Else the newest, to more
// storers. The newest first would not do: a shard's checkpoint is ahead of the last stage until it gets there (the
// steps in flight, several chunks in a prompt), and one past the bound is of no use to a node that takes the shard
// over meanwhile; nor the oldest first: copies that fell behind (a slow link, a silent storer) would go out farther
// and farther behind the last stage, and one more than chunks_kept chunks behind it is of no use either (the values
// after it are gone, R3). A checkpoint's round goes to the storers in turn, from the one after the last given a copy;
// it begins when the checkpoint is chosen, and goes on while it stays chosen.
void NodeProtocol::push_choose(RequestState &c, int32_t line)
{
	auto &k = c.checkpoints;
	int32_t hi = std::max({ attempt_start(c.attempt), top(c), k.common });
	if (c.state.done != NO_STATE)
		hi = std::max(hi, c.state.done - in_flight_at(c, c.state.done));
	int32_t past = k.out;
	for (const auto &p : k.copies)
		past = std::max(past, p.step);
	int32_t usable = NO_STATE, oldest = NO_STATE, newest = NO_STATE;
	if (auto it = checkpoints.find(c.id); it != checkpoints.end())
		for (const auto &[q, h] : it->second) {
			const int32_t s = q.second;
			if (q.first != shard || s < line)
				continue;
			newest = std::max(newest, s);
			if (s <= past)
				continue;
			if (s <= hi)
				usable = std::max(usable, s);
			if (oldest == NO_STATE || s < oldest)
				oldest = s;
		}
	const int32_t t = usable != NO_STATE ? usable : oldest != NO_STATE ? oldest : newest;
	if (t != NO_STATE && t != k.push) {
		k.push = t;
		k.push_left.clear();
		std::vector<int> to = pushed_by(c, id, Name{ V_CHECKPOINT, 0, shard, t }, directory.storers_off(shard));
		std::sort(to.begin(), to.end());
		auto first = std::upper_bound(to.begin(), to.end(), k.push_turn);
		k.push_left.insert(k.push_left.end(), first, to.end());
		k.push_left.insert(k.push_left.end(), to.begin(), first);
	}
	if (k.push != NO_STATE && k.push < line)
		k.push_left.clear();
}

// C1: a copy of checkpoint n to storer x, unasked (D3: straight, behind the copies begun before it), whether its bytes
// were here or read again
void NodeProtocol::push_copy(const RequestState &c, const Name &n, int x, const std::vector<char> &data)
{
	Msg m = msg(K_CHECKPOINT, c.id, c.attempt);
	set_name(m.h, n);
	counts.checkpoints_pushed_bytes += send_given({ c.id, n, x }, -1, m.h, data, nullptr);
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
	up.unsend(req_id_, below);
	up.forget_checkpoints(req_id_, below);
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
	up.expire(now, ms_ns(set.wait_in_ms));
	const uint64_t life = s_ns(set.expire_s);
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
// node with a usable state takes only its own farther on, between two steps: read from its storage, it saves the
// steps between and loses nothing (it took the state it has before it heard the bound rise, say); one whose state
// cannot go on (stuck_takes: in the middle of a step too) any farther on than it. A state past that bound is ahead of
// the rest of the request: the stage after waits for outputs of the steps it skips, which nobody makes again.
NodeProtocol::Source NodeProtocol::best_source(const RequestState &c) const
{
	Source b;
	const bool stuck = c.state.held && c.wait.stuck;
	if (!ready || (c.computing.on && !(stuck && set.stuck_takes)))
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
	if (c.state.held && !(stuck && set.stuck_takes))	// its own alone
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
						 [&](int x) { return pushes_here(c, x, true); });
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

// D3 at the taker: what it takes of a checkpoint or a whole state coming in pieces: as its state (0: a whole state
// given that it takes, steps.cpp, or the checkpoint it pulls to start from, C6), as a copy it keeps (1, C1), or
// not (-1)
int NodeProtocol::bulk_class(const RequestState &c, const Name &n) const
{
	if (n.kind == V_STATE)
		return n.at == shard && takes_state(c, n.step) ? 0 : -1;
	if (n.kind != V_CHECKPOINT)
		return -1;
	const Source b = best_source(c);
	if (fetching(c) && n.at == shard && !b.own && n.step == b.step)
		return 0;
	return keeps_checkpoint(c, n.at, n.step) ? 1 : -1;
}

// D3 at the taker: the rest of what comes to it in pieces, asked of each giver by piece (WANT_THESE), so that the
// pieces asked and not come are at most its window (Downlink::window, of the longest trip among the givers asked): its
// link down, not its givers', sets the pace, however many give at once, and a value to it waits behind a
// millisecond of them at most. Asked a batch at a time (a millisecond of the link, or a quarter of the window if
// more; less only for the last of one) once there is room for it; what it takes as its state before the copies it
// keeps, those of one kind in turn, a batch each; of each, the pieces lost first, then the next in order.
void NodeProtocol::bulk_asks()
{
	struct T {
		RequestState *c;
		Name n;
		Coming *k;
		int src;
	};
	std::vector<T> by[2];
	int waiting = 0;
	for (auto &[r, c] : requests)
		for (auto &[n, k] : c.kept.coming) {
			if ((n.kind != V_CHECKPOINT && n.kind != V_STATE) || k.from.empty() || !k.asked.rounds)
				continue;
			waiting += k.asked.waiting;
			const int cls = bulk_class(c, n);
			if (cls >= 0 && there(k.from.begin()->first) && k.to_ask() > 0)
				by[cls].push_back(T{ &c, n, &k, k.from.begin()->first });
		}
	std::vector<T> &ts = by[0].empty() ? by[1] : by[0];
	if (ts.empty())
		return;
	uint64_t trip = 0;
	for (const T &t : ts)
		trip = std::max(trip, down.trip_of(t.src));
	const int window = down.window(trip), batch = std::max(link.burst_pieces(), window / 4);
	int room = window - waiting;
	for (size_t j = 0; j < ts.size(); j++) {
		const T &t = ts[(down.turn + j) % ts.size()];
		if (room < std::min(batch, t.k->to_ask()))
			break;
		down.turn = (down.turn + j + 1) % ts.size();
		const int before = t.k->asked.waiting;
		int lost = 0;
		Want w = t.k->ask(t.n, batch, now, lost);
		if (!w.count)
			continue;
		room -= t.k->asked.waiting - before;
		counts.repaired += (uint64_t)lost;
		counts.repaired_bytes += (uint64_t)lost * (uint64_t)link.datagram_max;
		counts.bulk_asks++;
		Msg m = msg(K_PULL, t.c->id, t.c->attempt);
		m.h.aux = 1;
		m.data = pack_wants({ w });
		// the way its pieces come: straight, or through the node that passes them on (the giver answers the way
		// the ask came): one copy of the ask and of its answer
		if (const int r = t.k->asked.via; r >= 0 && r != t.src && set.relay)
			to(r, relay_wrap(msg(K_RELAY), t.src, m), false);
		else
			to(t.src, std::move(m), false);
	}
}

// C6, C1: a checkpoint partly in (or a whole state given, steps.cpp), its pieces of the node they came from (its copy:
// another node's may not be of the same bytes, D1), the rest asked of it at this node's pace (bulk_asks). The pieces
// asked and not come are lost, and asked again, when nothing came for quiet_ms and as long as that node's answers
// take (its last, its shortest if longer) once some came since the last ask (as it asked); when nothing came since
// it, after wait_in_ms (that node may be busy, or what crosses the network before its answer long: the ask itself
// may be lost); not before the time that node said they wait on its link up till (told: asked again, they waited
// there still, behind what it sends first). An answer slow to come is no reason to drop what came, nor a node
// that says what was asked waits on its link. Of a node that is gone, or has said it has not it, or has sent
// nothing asked, nor said it waits, for gone_ms (gone, to this node), no more: what came of it goes, and a
// checkpoint waited for is pulled again (C6); one pushed to this node is one copy less. One it takes no more (it has
// it, or no longer pulls or keeps it): what came of it goes.
void NodeProtocol::checkpoint_pieces(RequestState &c, const Name &n)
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
	Coming::Asked &a = k->second.asked;
	if (bulk_class(c, n) < 0 || !there(src) || (said && said != HAS && said != COMING) ||
	    (a.waiting > 0 && reached(std::max(a.since, a.told) + ms_ns(set.gone_ms)))) {
		c.kept.coming.erase(k);
		c.wait.from.erase(n);
		return;
	}
	if (a.waiting <= 0)
		return;
	const uint64_t answer = std::max(down.trip_of(src), down.last_trip(src));
	const uint64_t due = std::max(a.came_t >= a.t ? a.came_t + ms_ns(set.quiet_ms) + answer : a.t + ms_ns(set.wait_in_ms), a.told);
	if (!reached(due))
		return;
	counts.pulled_pieces++;
	k->second.all_lost();
}

// D3 at the taker, each tick: of what comes to it in pieces, what goes and what is taken for lost (checkpoint_pieces),
// then the rest asked (bulk_asks)
void NodeProtocol::bulk_tick()
{
	for (auto &[r, c] : requests)
		push_next(c);
	for (auto &[r, c] : requests) {
		std::vector<Name> ns;
		for (const auto &[n, k] : c.kept.coming)
			if (n.kind == V_CHECKPOINT || n.kind == V_STATE)
				ns.push_back(n);
		for (const Name &n : ns)
			checkpoint_pieces(c, n);
	}
	bulk_asks();
}
