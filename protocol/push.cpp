// The push feature: what a node computes is sent at once to the nodes that will need it, so that they
// do not have to pull. A hint, not a decision: two nodes that both push send the same bits twice; if
// none pushes, the value is pulled by name. Left out altogether, every request still
// completes, slower. A value larger than a datagram goes in pieces (pieces.h).
//
// One node of a shard pushes each value (Settings::pushers): its partial sums the lowest-numbered of those
// whose record says its state is usable and not more than a step short of the others' (as of one time), what its
// stage hands on the highest-numbered (pushes_by_record).
// Pushing is what costs when every node of a shard computes: each more pusher is as many more partial sums
// on every link of the stage. The others compute all the same and push
// only where shown that the pushes are not arriving (rule L): a node that pulls a value this node computed
// a while ago, having none of it and having waited for it since before it should have come, is pushed to
// by this node too for the next two poll periods, it alone; when most of the nodes that take a value are,
// this node pushes it as the pusher does. By then the records say who is the lowest.
#include <algorithm>

#include "protocol/node.h"

// Node x pushes what its shard makes, by the records this node has (of itself: its own state): an all-reduce's
// partial sums and the tokens, when it is one of the lowest-numbered Settings::pushers nodes of its shard whose
// records say usable; what the stage hands on and the checkpoints (output), when it is one of the
// highest-numbered as many. A shard with one such node: it pushes everything, as before; with two, the
// stage's all-reduces do not wait on a link up that carries the stage's output to the next stage's nodes, nor
// a checkpoint, and the other node's link up is used. A node more than a step short of another of them (one that
// ran again after being stopped, catching up) does not count: it would push late, and the nodes that take what it
// pushes would wait for nothing. Steps are compared as of one time, as a node's steps done only grow: a record
// with this node's own step done when it was taken, or with a record taken no later; this node's own step now
// with any record. A record is told once a poll period, and while the nodes go together it is as many steps short
// of what they have done since as the steps done in between, several when steps are short: compared with what is
// newer, every node would take the others for ones catching up, and each would push.
bool NodeProtocol::pushes_by_record(const RequestState &c, int x, bool output) const
{
	const int32_t q = x == id ? shard : directory[x].shard;
	if (q < 0)
		return false;
	auto record = [&](int y) -> const Peer * {	// node y's record in this attempt (none of this node)
		auto p = c.heard.peers.find(y);
		return y != id && p != c.heard.peers.end() && p->second.attempt == c.attempt ? &p->second : nullptr;
	};
	auto short_of = [&](int a, int b) {	// a more than a step short of b as of one time
		const Peer *pa = record(a), *pb = record(b);
		if (a == id)
			return pb && pb->done != NO_STATE && c.state.done != NO_STATE && pb->done > c.state.done + 1;
		if (!pa || pa->done == NO_STATE)
			return false;
		if (b == id)
			return pa->mine != NO_STATE && pa->done < pa->mine - 1;
		return pb && pb->done != NO_STATE && pb->at <= pa->at && pa->done < pb->done - 1;
	};
	std::vector<int> on;	// the others usable on q
	if (q == shard && x != id && usable(c))
		on.push_back(id);
	for (int y : directory.holders(q))
		if (const Peer *p = record(y); y != x && there(y) && p && p->usable)
			on.push_back(y);
	auto behind = [&](int a) {
		if (a != x && short_of(a, x))
			return true;
		for (int b : on)
			if (b != a && short_of(a, b))
				return true;
		return false;
	};
	if (behind(x))
		return false;
	int before = 0, after = 0;
	for (int y : on)
		if (!behind(y)) {
			before += y < x;
			after += y > x;
		}
	return (output ? after : before) < set.pushers;
}

// Rule L: of the nodes that take a value (takers), those this node pushes it to now; all: most of them are
// among them, so it goes to every one of them, as the pusher's does
std::vector<int> NodeProtocol::push_to(const RequestState &c, const std::vector<int> &takers, bool &all) const
{
	std::vector<int> out;
	for (const auto &[x, until] : c.kept.push_to)
		if (now < until && std::find(takers.begin(), takers.end(), x) != takers.end())
			out.push_back(x);
	all = all || (!takers.empty() && 2 * out.size() > takers.size());
	return out;
}

// Rule L's evidence: a value this node made (born: when it had it, or its push left), pulled by node or client
// src that had none of it, after it should have come by push (trip_ms, and its bytes at trip_mbit), src having
// waited for it since before then (when it says how long: waited_ms, -1 not said). Then the pushes do not reach
// src; this node pushes to it too for the next two poll periods, unless its own push went to src (sent_there:
// pushing again would not reach it better). One that began to wait later (it came to the value after it was
// pushed, or did not take it then) shows nothing of the pushes.
void NodeProtocol::late(RequestState &c, int src, uint64_t born, size_t bytes, int32_t waited_ms, bool sent_there)
{
	const uint64_t due = born + lay.ns(set.trip_ms) + (uint64_t)((double)bytes * 8e3 / set.trip_mbit);
	if (now <= due || sent_there)
		return;
	if (waited_ms >= 0 && now - std::min<uint64_t>(now, (uint64_t)waited_ms * 1000000) > due)
		return;
	uint64_t &until = c.kept.push_to[src];
	counts.rule_l_times += now >= until;
	until = now + 2 * lay.ns(set.poll_ms);
}

// What this node sends leaves its link up one message after another (a multicast once); it
// reckons when the link is free, at its link's rate
uint64_t NodeProtocol::link_ns(uint64_t bytes) const
{
	return (uint64_t)((bytes + sizeof(MsgHeader)) * 8.0 / (set.link_mbit * 1e6) * 1e9);
}

void NodeProtocol::on_link(size_t bytes)
{
	up_free = std::max(up_free, now) + link_ns(bytes);
}

// The access switches do not route multicast (docs/emulator.md): a partial sum multicast reaches only the
// nodes of the stage under the sender's switch, and each of the others gets a copy of its own, in the
// same datagrams. The layout says which switch each node is under; one switch (as before them) changes
// nothing.
void NodeProtocol::note_switches()
{
	for (int n = 0; n < lay.N && n < (int)lay.leaf.size(); n++) {
		switches |= lay.leaf[n] != lay.leaf[0];
		homes_under[{ lay.leaf[n], lay.stage(lay.home(n)) }]++;
	}
}

// a node's switch (-1: a client, or one the layout does not place)
int NodeProtocol::switch_of(int x) const
{
	return x >= 0 && x < lay.N && x < (int)lay.leaf.size() ? lay.leaf[x] : -1;
}

// Node x on shard q: the nodes of the other shards of q's stage under another switch than x's (into away),
// and whether one is under x's: one the directory has, or one whose home shard is on the stage (early on
// the directory may not have them yet)
bool NodeProtocol::near_and_away(int x, int q, std::vector<int> &away) const
{
	const int sw = switch_of(x), g = lay.stage(q);
	auto h = homes_under.find({ sw, g });
	bool near = h != homes_under.end() && h->second > (lay.stage(lay.home(x)) == g ? 1 : 0);
	for (int r = 0; r < lay.P; r++) {
		if (r == lay.rank(q))
			continue;
		for (int y : directory.holders(lay.shard(g, r)))
			if (y == x)
				continue;
			else if (switch_of(y) == sw)
				near = true;
			else
				away.push_back(y);
	}
	return near;
}

// A value sent to a node is on its way until it has left this node's link up (as this node reckons it): it is
// not sent to that node again before. After that, the node it went to judges by its own link what came (R4).
bool NodeProtocol::in_flight(const Value &v, int x) const
{
	auto a = v.sent.find(x);
	if (a != v.sent.end() && now < a->second)
		return true;
	a = v.sent.find(-1);	// the multicast: only to the nodes under this node's switch
	return a != v.sent.end() && now < a->second && (!switches || switch_of(x) == switch_of(id));
}

// this node's push of the value went to x (a multicast: x under this node's switch), not an answer to it
bool NodeProtocol::sent_there(const Value &v, int x) const
{
	return v.pushed.count(x) || (v.pushed.count(-1) && (!switches || switch_of(x) == switch_of(id)));
}

void NodeProtocol::gone_to(Value &v, int x)
{
	v.sent[x] = up_free;
}

// A value to node x in pieces (those w wants, when given; one datagram when it fits), each as NodeProtocol::to
// sends a datagram; the bytes of data sent
size_t NodeProtocol::send_pieces(int x, const Msg &m, const Want *w, size_t *pieces)
{
	std::vector<Msg> ps = pieces_of(Msg(m), (size_t)set.datagram_max, w);
	if (pieces)
		*pieces = ps.size();
	return send_these(x, std::move(ps));
}

size_t NodeProtocol::send_these(int x, std::vector<Msg> &&ps)
{
	const uint16_t heard = hears(x) ? HEARD : 0;
	if (x < lay.N)
		directory.link(x).sent_to(now);
	size_t bytes = 0;
	for (Msg &p : ps) {
		p.h.src = id;
		p.h.flags = (uint16_t)((p.h.flags & ~HEARD) | heard);
		on_link(p.data.size());
		bytes += p.data.size();
	}
	net.datagrams_to(x, std::move(ps));
	return bytes;
}

// What a stage hands on, in pieces, to several nodes one after another: the first piece to each of them first,
// saying (aux: 1 + milliseconds) when the rest to it will have left this node's link up, then the rest to each in
// turn. A node that waits for it knows it is on its way, behind what goes before it on this node's link, and does
// not take it for lost meanwhile: nothing else of this node's could tell it in time, as it would wait on the same
// link (R4).
void NodeProtocol::send_in_turn(const std::vector<int> &xs, const Msg &m)
{
	std::vector<Msg> ps = pieces_of(Msg(m), (size_t)set.datagram_max);
	if (ps.size() < 2 || xs.size() < 2) {
		for (int x : xs)
			send_these(x, std::vector<Msg>(ps));
		return;
	}
	uint64_t rest = 0;	// the rest's time on the link, to one node
	for (size_t i = 1; i < ps.size(); i++)
		rest += link_ns(ps[i].data.size());
	uint64_t t = std::max(up_free, now) + xs.size() * link_ns(ps[0].data.size());
	for (int x : xs) {
		t += rest;
		std::vector<Msg> first(1, ps[0]);
		first[0].h.aux = (int32_t)std::min<uint64_t>((t - now + 999999) / 1000000, INT32_MAX - 1) + 1;
		send_these(x, std::move(first));
	}
	for (int x : xs)
		send_these(x, std::vector<Msg>(ps.begin() + 1, ps.end()));
}

// an all-reduce's partial sum: to the stage (multicast), and the same pieces to each node of the stage under
// another switch; what the stage hands on: to the nodes of this rank in the next stage. A node that pushes only
// by rule L sends it to the nodes it pushes to, or, most of those that take it being among them, as the pusher.
void NodeProtocol::push(RequestState &c, const Name &n, Value &v)
{
	if (set.pushers <= 0)
		return;
	const int g = lay.stage(shard), k = lay.rank(shard);
	std::vector<int> takers;
	if (n.kind == V_HIDDEN)
		takers = directory.holders(lay.shard(g + 1, k));
	else
		for (int r = 0; r < lay.P; r++)
			if (r != k)
				for (int x : directory.holders(lay.shard(g, r)))
					takers.push_back(x);
	bool all = pushes_by_record(c, id, n.kind == V_HIDDEN);
	const bool by_rule_l = !all;
	const std::vector<int> only = push_to(c, takers, all);
	if (!all && only.empty())
		return;
	if (by_rule_l && all)
		counts.pushed_rule_l_all++;
	const Msg m = value_msg(c, n, v);
	// only to the nodes still there (push_there; a node not heard from pulls what it lacks)
	auto skip = [&](int x) { return set.push_there && !there(x); };
	auto one = [&](int x) {
		count_push(by_rule_l, m.data.size());
		send_pieces(x, m, nullptr);
		gone_to(v, x);
		v.pushed.insert(x);
	};
	if (!all || n.kind == V_HIDDEN) {
		std::vector<int> xs;
		for (int x : all ? takers : only)
			if (!skip(x))
				xs.push_back(x);
		if (n.kind == V_HIDDEN) {
			send_in_turn(xs, m);
			for (int x : xs) {
				count_push(by_rule_l, m.data.size());
				gone_to(v, x);
				v.pushed.insert(x);
			}
		} else
			for (int x : xs)
				one(x);
	} else {
		std::vector<int> away;
		const bool near = !switches || near_and_away(id, shard, away);
		if (near) {
			count_push(by_rule_l, m.data.size());
			std::vector<Msg> ps = pieces_of(Msg(m), (size_t)set.datagram_max);
			for (const Msg &p : ps)
				on_link(p.data.size());
			net.multicasts(std::move(ps));
			gone_to(v, -1);
			v.pushed.insert(-1);
		}
		for (int x : away) {
			if (skip(x))
				continue;
			counts.pushed_away++;
			counts.pushed_away_bytes += m.data.size();
			one(x);
		}
	}
	v.out = up_free;
}

void NodeProtocol::count_push(bool by_rule_l, size_t bytes)
{
	counts.pushed++;
	counts.pushed_bytes += bytes;
	if (by_rule_l) {
		counts.pushed_rule_l++;
		counts.pushed_rule_l_bytes += bytes;
	}
}

// a step's token: the last stage's nodes tell stage 0 (the next step's input); they and stage 0's
// tell the request's clients. A node that pushes only by rule L, those it pushes to.
void NodeProtocol::push_token(RequestState &c, int32_t step)
{
	auto it = c.kept.ys.find(step);
	if (it == c.kept.ys.end() || set.pushers <= 0)
		return;
	std::vector<int> takers;
	if (lay.last_stage(shard) && lay.G > 1)
		takers = directory.holders(lay.shard(0, lay.rank(shard)));
	if ((lay.last_stage(shard) || lay.first_stage(shard)) && it->second.token != NO_TOKEN)
		for (const auto &[cl, t] : c.clients.heard)
			if (now - t <= lay.ns(set.gone_ms))
				takers.push_back(cl);
	bool all = pushes_by_record(c);
	const bool by_rule_l = !all;
	const std::vector<int> only = push_to(c, takers, all);
	const Msg m = token_msg(c, step, it->second);
	for (int x : all ? takers : only) {
		count_push(by_rule_l, m.data.size());
		to(x, Msg(m), false);
	}
}
