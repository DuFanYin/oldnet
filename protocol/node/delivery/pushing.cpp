// Pushing (pushing.h). The push feature: what a node computes is sent at once to the nodes that will need it, so that they
// do not have to pull. A hint, not a decision: two nodes that both push send the same bits twice; if
// none pushes, the value is pulled by name. Left out altogether, every request still
// completes, slower. A value larger than a datagram goes in pieces (pieces.h); to a node that it goes to from this
// node alone, with its parity after them (with_parity). A value of one datagram has no parity.
//
// One node of a shard pushes each value (Settings::pushers; a slice two): of those the evidence shows furthest along
// (by the records: pushes_by_record and pushes_to, pushers.h, which tell how).
// Pushing is what costs when every node of a shard computes: each more pusher is as many more partial sums
// on every link of the stage. The others compute all the same and push
// only where shown that the pushes are not arriving (Pushing to the late; rule_l in the names of its counts): a node
// that pulls a value this node computed a while ago, having none of it and having waited for it since before it should
// have come, is pushed to by this node too for the next two poll periods, it alone; when most of the nodes that take a
// value are, this node pushes it as the pusher does. By then the records say who is the lowest.
#include "protocol/node/delivery/pushing.h"

#include <algorithm>

#include "protocol/node/delivery/pushers.h"

using namespace base;

namespace protocol {

Msg Pushing::value_msg(const NodeRequest &c, const ValueName &n, const Value &v) const
{
	Msg m;
	m.h = value_header(c, n, v);
	m.data = v.data;
	return m;
}

MsgHeader Pushing::value_header(const NodeRequest &c, const ValueName &n, const Value &v) const
{
	const uint64_t now = node.now();
	Msg m = transport.msg(K_VALUE, c.id, c.attempt, c.clients.age(now));
	ValueHeader h;
	h.name = n;
	h.step = ValueStep{ v.pos, v.T, v.final, v.again };
	h.last_stage_step = c.peers.top(c.attempt);	// how far the last stage is in this attempt, as the sender knows
	// how far this node is in that step, of its stage's all-reduces (not of the head's partial sum of a node of another
	// stage: made of the last stage's input, in no step of its own)
	if (ValueRoles::of_allreduce(n) && node.roles().sum_stage(n) == node.lay.stage(node.shard) && c.computing.on() &&
	    c.computing.step() == n.step)
		h.allreduces_done = c.computing.allreduces_done();
	encode(m.h, h);
	return m.h;
}

Msg Pushing::token_msg(const NodeRequest &c, int32_t step, const KeptToken &t) const
{
	const uint64_t now = node.now();
	Msg m = transport.msg(K_VALUE, c.id, c.attempt, c.clients.age(now));
	ValueHeader h;
	h.name = ValueName{ V_TOKEN, 0, 0, step };
	h.made_in_attempt = t.made && t.made == c.attempt;
	encode(m.h, h);
	m.data = pack_token(t.token);
	return m;
}

// Pushing and pushing to the late for value n, which this node made, of the nodes that take it (takers): those it
// pushes it to now (to). As one of its pushers (pushes_to): the takers of its own domain (here) and those of the other
// domains pushed_by gives. To the late alone (by_rule_l: a pusher to none of them): those a late pull showed it must
// push to (late, for two poll periods), or, most of the takers being among them, every taker, as a pusher's push goes
// (all; all too as a pusher). none(): nothing to push.
Pushing::Targets Pushing::targets(const NodeRequest &c, const ValueName &n, const std::vector<int> &takers)
{
	const uint64_t now = node.now();
	Targets p;
	p.here = pushes_to(c, node.id, n, node.id, node);
	std::vector<int> mine = pushed_by(c, node.id, n, takers, node);
	p.by_rule_l = !p.here && mine.empty();
	std::vector<int> shown = c.late.pushed_to(takers, now);	// to the late
	p.all = !p.by_rule_l || (!takers.empty() && 2 * shown.size() > takers.size());
	if (p.by_rule_l && p.all)
		counts.pushed_late_all++;
	p.to = p.by_rule_l && p.all ? takers : std::move(mine);
	for (int x : shown)
		if (std::find(p.to.begin(), p.to.end(), x) == p.to.end())
			p.to.push_back(x);
	return p;
}

// What this node made, to the nodes that take it: an all-reduce's partial sum whole, or this node's slice of its sum,
// to the stage (push_to_stage); the head's partial sum of a stage before the last, to its stage's partner
// (Layout::head_from); what the stage hands on, to the nodes of this rank in the next stage, in turn; the last stage's
// input to the head, to each stage this shard is the partner of, as a partial sum to its stage.
void Pushing::push(NodeRequest &c, const ValueName &n, const Value &v)
{
	if (node.set.pushers <= 0)
		return;
	const ValueRoles::Route r = node.roles().route(n);
	for (int32_t t : r.to)
		if (r.to_shard)
			push_to_shard(c, n, v, t);
		else
			push_to_stage(c, n, v, t);
}

// Value n to the nodes of shard q, in turn (what a stage hands on, a datagram of each value to each node in turn),
// by the pushers to the takers of their domain and those pushed_by gives, and to the late (pushing)
void Pushing::push_to_shard(NodeRequest &c, const ValueName &n, const Value &v, int q)
{
	const uint64_t now = node.now();
	const Targets how = targets(c, n, node.directory.holders(q));
	if (how.none())
		return;
	const MsgHeader h = value_header(c, n, v);
	std::vector<int> xs;	// only to the nodes still there (a node not heard from pulls what it lacks)
	for (int x : how.to)
		if (node.contacts.there(x, now))
			xs.push_back(x);
	std::vector<Transport::InTurn> in_turn;
	for (int x : xs)
		in_turn.push_back({ x, &h, &v.data, with_parity(c, n, node.id, x) });
	transport.send_in_turn(in_turn);
	for (int x : xs) {
		count_push(how.by_rule_l, v.data.size());
		c.values.push_went(n, Dest::node(x), transport.up.free_at());
	}
	c.values.push_leaves(n, transport.up.free_at());
}

// Value n to the nodes of stage s's shards (but this node's): to the stage (multicast), and the same pieces to each
// node of it in another domain that this node pushes to (pushes_to). A node that pushes only to the late sends it to
// the nodes it pushes to, or, most of those that take it being among them, as the pusher (pushing).
void Pushing::push_to_stage(NodeRequest &c, const ValueName &n, const Value &v, int s)
{
	const uint64_t now = node.now();
	std::vector<int> takers;
	for (int r = 0; r < node.lay.P; r++)
		if (node.lay.shard(s, r) != node.shard)
			for (int x : node.directory.holders(node.lay.shard(s, r)))
				takers.push_back(x);
	const Targets how = targets(c, n, takers);
	if (how.none())
		return;
	const MsgHeader h = value_header(c, n, v);
	std::vector<char> parity;	// its parity's bytes, made once (pushed_run)
	auto one = [&](int x) {
		count_push(how.by_rule_l, v.data.size());
		transport.send_run(x, pushed_run(c, n, h, v.data, x, parity));
		c.values.push_went(n, Dest::node(x), transport.up.free_at());
	};
	if (!how.all) {
		for (int x : how.to)
			if (node.contacts.there(x, now))	// only to the nodes still there (a node not heard from pulls what it lacks)
				one(x);
	} else {
		std::vector<int> away;
		const bool near = !node.lay.several_domains() || near_and_away(node.id, node.shard, s, away);
		if (near && (how.here || how.by_rule_l)) {
			count_push(how.by_rule_l, v.data.size());
			const PieceRun r = pushed_run(c, n, h, v.data, node.id, parity);
			r.each([&](const MsgHeader &, const char *, size_t k) { transport.up.sent(now, k); });
			net.pieces_multicast(r, s);
			c.values.push_went(n, Dest::multicast(s), transport.up.free_at());
		}
		for (int x : away) {
			if (!node.contacts.there(x, now) || std::find(how.to.begin(), how.to.end(), x) == how.to.end())
				continue;
			counts.pushed_away++;
			counts.pushed_away_bytes += v.data.size();
			one(x);
		}
	}
	c.values.push_leaves(n, transport.up.free_at());
}

// A multicast reaches one domain (Layout: the access switches do not route it, docs/emulator.md): a partial sum
// multicast reaches only the nodes of the stage in the sender's domain, and each of the others gets a copy of
// its own, in the same datagrams. One domain (as before them) changes nothing.
//
// Node x on shard q, a multicast to stage g: the nodes of g's shards (but q) in another domain than x's (into away),
// and whether one is in x's: one the directory has, or one whose home shard is on the stage (early on the
// directory may not have them yet)
bool Pushing::near_and_away(int x, int q, int g, std::vector<int> &away) const
{
	const int d = node.lay.domain_of(x);
	bool near = node.lay.homes_in(d, g) > (node.lay.stage(node.lay.home(x)) == g ? 1 : 0);
	for (int r = 0; r < node.lay.P; r++) {
		if (node.lay.shard(g, r) == q)
			continue;
		for (int y : node.directory.holders(node.lay.shard(g, r)))
			if (y == x)
				continue;
			else if (node.lay.domain_of(y) == d)
				near = true;
			else
				away.push_back(y);
	}
	return near;
}

// An all-reduce's partial sum in slices: each slice to the nodes of the shard of its rank (this node's own rank's it
// adds itself), in turn. By a pusher of partial sums, to the takers it pushes to (pushes_to), or, to the late, to the
// nodes it pushes to (to all of a slice's, most of them being among those): pushing
void Pushing::push_slices(NodeRequest &c, uint32_t allreduce, int32_t step)
{
	const uint64_t now = node.now();
	if (node.set.pushers <= 0)
		return;
	const int g = node.lay.stage(node.shard), k = node.lay.rank(node.shard);
	std::vector<MsgHeader> hs(node.lay.P);	// each slice's header; its bytes the kept slice's, sent in place
	std::vector<Transport::InTurn> to;
	std::vector<int> of;	// each one's slice
	for (int s = 0; s < node.lay.P; s++) {
		if (s == k)
			continue;
		const ValueName n{ V_PARTIAL, (uint8_t)allreduce, node.shard, step, (uint8_t)(s + 1) };
		const Targets how = targets(c, n, node.directory.holders(node.lay.shard(g, s)));
		if (how.none())
			continue;
		const Value &v = c.values.at(n);
		hs[s] = value_header(c, n, v);
		for (int x : how.to)
			if (node.contacts.there(x, now)) {	// only to the nodes still there
				to.push_back({ x, &hs[s], &v.data, with_parity(c, n, node.id, x) });
				of.push_back(s);
				count_push(how.by_rule_l, v.data.size());
			}
	}
	transport.send_in_turn(to);
	for (size_t i = 0; i < to.size(); i++) {
		const ValueName n{ V_PARTIAL, (uint8_t)allreduce, node.shard, step, (uint8_t)(of[i] + 1) };
		c.values.push_went(n, Dest::node(to[i].to), transport.up.free_at());
		c.values.push_leaves(n, transport.up.free_at());
	}
}

// a step's token: the last stage's nodes tell stage 0 (the next step's input); they and stage 0's
// tell the request's clients. A node that pushes only to the late, those it pushes to (pushing).
void Pushing::push_token(NodeRequest &c, int32_t step)
{
	const uint64_t now = node.now();
	const KeptToken *y = c.values.token(step);
	if (!y)
		return;
	std::vector<int> takers;
	if (node.lay.last_stage(node.shard) && node.lay.G > 1)
		takers = node.directory.holders(node.lay.shard(0, node.lay.rank(node.shard)));
	if ((node.lay.last_stage(node.shard) || node.lay.first_stage(node.shard)) && y->token != NO_TOKEN)
		for (int cl : c.clients.heard_within(now, ms_ns(node.set.gone_ms)))
			takers.push_back(cl);
	const ValueName t{ V_TOKEN, 0, 0, step };
	const Targets how = node.set.pushers > 0 ? targets(c, t, takers) : Targets{};
	const Msg m = token_msg(c, step, *y);
	for (int x : how.to) {	// one datagram: no parity
		count_push(how.by_rule_l, m.data.size());
		transport.to(x, Msg(m), false);
	}
	keep_promises(c, t, [&] { return m; }, true,
		      [&](int x) { return std::find(how.to.begin(), how.to.end(), x) != how.to.end(); });
}

// A value this node made (kept as v): pushed, and the nodes promised told (keep_promises)
void Pushing::made_value(NodeRequest &c, const ValueName &n, const Value &v)
{
	push(c, n, v);
	keep_promises(c, n, [&] { return value_msg(c, n, v); }, v.data.size() <= (size_t)link.datagram_max,
		      [&](int x) { return sent_there(v, x); });
}

// The value n is made (msg_of: its message, fits: in a datagram): the nodes promised are told, unless this node's
// push went to them: given it when they asked for it (WANT_ASK) and it fits a datagram, else told that this node has
// it (NAME_HAVE; they pull its pieces from one node). Only a node that waited and asked is told: no message more when
// nothing fails.
void Pushing::keep_promises(NodeRequest &c, const ValueName &n, const std::function<Msg()> &msg_of, bool fits,
				 const std::function<bool(int)> &pushed)
{
	const uint64_t now = node.now();
	const std::map<int, bool> askers = c.values.take_promises(n);
	for (const auto &[x, ask] : askers) {
		if (pushed(x))
			continue;
		counts.promises_kept++;
		if (ask && fits) {
			if (n.kind == V_TOKEN)
				transport.answer(ReturnPath{ x }, msg_of(), false);
			else
				transport.send_pieces(x, msg_of(), nullptr);
			continue;
		}
		Msg a = transport.msg(K_RECORD, c.id, c.attempt, c.clients.age(now));
		ValueName said = n;
		said.kind |= NAME_HAVE;
		RecordMsg no;
		no.why = REC_NO;
		no.coming_ms = 0;	// none on its way (NAME_COMING)
		no.record = own.next_record(false);
		no.names = { said };
		encode(a, no);
		transport.answer(ReturnPath{ x }, std::move(a), false);
	}
}

void Pushing::count_push(bool by_rule_l, size_t bytes)
{
	counts.pushed++;
	counts.pushed_bytes += bytes;
	if (by_rule_l) {
		counts.pushed_late++;
		counts.pushed_late_bytes += bytes;
	}
}

// Whether node x pushes value n, which its shard makes, to node y with its parity, if n is in pieces: no other node of
// x's shard pushes it to y, by the records this node has (pushes_to, as y judges): the pusher judges so where it
// goes (with_parity), the taker what to wait for (pull_pieces). Nothing after the last piece of a value from its sender
// shows that it was lost (Pull), which would be found only once the link is quiet, and a piece lost before it costs a
// pull and its answer: from one node, its parity (parity_of) goes after all else of the push, which shows that
// every piece went, and puts any one piece lost together without a pull; from more (a slice,
// pushers_of), the others' are the copies. A value of one datagram has no parity (pieces.h): its loss shows by what its sender sends
// after it. None with Settings::parity off.
bool Pushing::with_parity(const NodeRequest &c, const ValueName &n, int x, int y) const
{
	if (!node.set.parity)
		return false;
	for (int z : node.directory.holders(x == node.id ? node.shard : node.directory[x].shard))
		if (z != x && pushes_to(c, z, n, y, node))
			return false;
	return true;
}

// value n (header h, bytes data) in pieces, as pushed to node y (to the takers of this node's domain: y = this node),
// with their parity after them where it goes so (with_parity) and is of more than one: its bytes made into `parity`
// the first time they are needed, kept there for the other nodes it is pushed to
PieceRun Pushing::pushed_run(const NodeRequest &c, const ValueName &n, const MsgHeader &h, const std::vector<char> &data,
			     int y, std::vector<char> &parity) const
{
	PieceRun r = PieceRun::of(h, data, (size_t)link.datagram_max);
	if (r.count() > 1 && with_parity(c, n, node.id, y)) {
		r.with_parity = true;
		if (parity.empty())
			parity = parity_bytes(data, (size_t)link.datagram_max);
		r.parity = &parity;
	}
	return r;
}

// The multicast that reaches node x, among the places a value went to (ValueDestinations::on_its_way, pushed_to): its stage's (x on the
// shard the directory has, or its home shard: early on the directory may not have it yet). None: x is no node
std::optional<Dest> Pushing::mc_of(int x) const
{
	if (!node.lay.is_node(x))
		return std::nullopt;
	const int32_t q = x == node.id ? node.shard : node.directory[x].shard >= 0 ? node.directory[x].shard : node.lay.home(x);
	if (q < 0)
		return std::nullopt;
	return Dest::multicast(node.lay.stage(q));
}

// A value sent to a node is on its way until it has left this node's link up (as this node reckons it): it is
// not sent to that node again before. After that, the node it went to judges by its own link what came (Pull).
bool Pushing::in_flight(const Value &v, int x) const
{
	const uint64_t now = node.now();
	if (v.dest.on_its_way(Dest::node(x), now))
		return true;
	const std::optional<Dest> m = mc_of(x);	// the multicast to its stage
	return m && v.dest.on_its_way(*m, now) && node.lay.multicast_reaches(node.id, x);
}

// this node's push of the value went to x (by itself, or the multicast to its stage), not an answer to it
bool Pushing::sent_there(const Value &v, int x) const
{
	const std::optional<Dest> m = mc_of(x);
	return v.dest.pushed_to(Dest::node(x)) || (m && v.dest.pushed_to(*m) && node.lay.multicast_reaches(node.id, x));
}

// A pusher's checkpoints go to the storers off its shard so that one whole copy is out of the shard as soon as its link
// allows, and none waits on a storer that is slow or silent. Its link serves the copies in the order begun, behind
// everything else it sends (Uplink::add): a copy begun later goes only when none begun before it has pieces waiting, so
// the first is as quick as alone (shared, a copy to each of s storers of each of k checkpoints taken meanwhile would
// each have 1/(s k) of what the link has left after the values, and none would be whole until all are), and one whose
// storer asks nothing holds back none of the others (one at a time, it held them all for up to gone_ms). A copy begins
// once none on its way has pieces waiting here (the link has room: it holds the bytes of the copies it serves, no
// more): of the checkpoint chosen (CheckpointReplication::next, choose), to the storer next in its round, while this node holds
// the bytes of at most two checkpoints for its copies (CheckpointReplication::copy_begins), its bytes read again if they are no
// longer here; the storer takes it if its storage has room (Node::copy_room). A copy ends as CheckpointReplication::review
// says. Called each tick and whenever the link is free, not only when a checkpoint is taken: a node that becomes its
// shard's pusher (the one before it gone) sends those it holds, though it takes none then.
void Pushing::push_copies(NodeRequest &c)
{
	const uint64_t now = node.now();
	const CheckpointsKept kept = checkpoints_kept(c);
	const CheckpointReplication::Reviewed r =
		c.replication.review(c.id, node.shard, kept, now, ms_ns(node.set.gone_ms), transport.up, checkpoints);
	for (const BulkId &g : r.ended)
		transport.up.push_ended(g);
	if (!r.room || !(node.set.pushers > 0 && pushes_here(c, node.id, true, node)))
		return;
	const int32_t t = c.replication.next(kept, c.state, c.peers.top(c.attempt), checkpoints.of(c.id), c.shape.M(), node);
	c.replication.choose(t, kept, [&] {
		return pushed_by(c, node.id, ValueName{ V_CHECKPOINT, 0, node.shard, t }, node.directory.storers_off(node.shard), node);
	});
	if (c.replication.push_left().empty())
		return;
	const ValueName n{ V_CHECKPOINT, 0, node.shard, c.replication.push() };
	// the checkpoints whose bytes it holds for its copies: given lately (kept as StoredCheckpoints::expire keeps them),
	// or being read for one
	std::set<int32_t> held = transport.up.checkpoints_given(c.id, node.shard, now, ms_ns(node.set.ask_after_ms));
	for (const CheckpointReplication::Copy &p : c.replication.copies())
		if (checkpoints.read_for_copy_to(c.id, node.shard, p.step, p.to))
			held.insert(p.step);
	const int x = c.replication.copy_begins(now, held);
	if (x < 0)
		return;
	transport.up.push_begun({ c.id, n, x });
	counts.checkpoints_pushed++;
	if (auto g = transport.up.bytes(c.id, n)) {
		push_copy(c, n, x, *g);
		transport.pace();
	} else
		checkpoints.read_for_copy(c.id, node.shard, n.step, x);
}

// A copy of checkpoint n to storer x, unasked (On its way: straight, behind the copies begun before it), whether its
// bytes were here or read again
void Pushing::push_copy(const NodeRequest &c, const ValueName &n, int x, const std::vector<char> &data)
{
	const uint64_t now = node.now();
	Msg m = transport.msg(K_CHECKPOINT, c.id, c.attempt, c.clients.age(now));
	encode(m.h, BulkHeader{ n });
	counts.checkpoints_pushed_bytes += transport.send_given({ c.id, n, x }, -1, m.h, data, nullptr);
}

// this node's partial sum in slices: each but its own rank's pushed to the shard of its rank (push_slices), and the
// nodes promised a slice told (keep_promises)
void Pushing::slices_made(NodeRequest &c, uint32_t allreduce, int32_t step)
{
	push_slices(c, allreduce, step);
	for (int s = 0; s < node.lay.P; s++) {
		const ValueName n{ V_PARTIAL, (uint8_t)allreduce, node.shard, step, (uint8_t)(s + 1) };
		const Value &v = c.values.at(n);
		keep_promises(c, n, [&] { return value_msg(c, n, v); }, v.data.size() <= (size_t)link.datagram_max,
			      [&](int x) { return sent_there(v, x); });
	}
}

void Pushing::shard_left(NodeRequest &c)
{
	for (const auto &p : c.replication.copies())
		transport.up.push_ended({ c.id, ValueName{ V_CHECKPOINT, 0, node.shard, p.step }, p.to });
	c.replication.shard_left();
}

}	// namespace protocol
