// The push feature: what a node computes is sent at once to the nodes that will need it, so that they
// do not have to pull. A hint, not a decision: two nodes that both push send the same bits twice; if
// none pushes, the value is pulled by name. Left out altogether, every request still
// completes, slower.
//
// One node of a shard pushes (Settings::pushers): the lowest-numbered of those whose record says its
// state is usable. Pushing is what costs when every node of a shard computes: each more pusher is
// as many more partial sums on every link of the stage. The others compute all the same and push
// only when shown that the pushes are not arriving: a value computed a while ago pulled by
// name, a node pushes too for the next two poll periods; by then the records say who is the lowest.
#include "protocol/node.h"

bool NodeProtocol::pusher(const RequestState &c) const
{
	return set.pushers > 0 && (now < c.kept.push_until || pushes_by_record(c));
}

// one of the lowest-numbered Settings::pushers nodes of the shard whose records say usable
bool NodeProtocol::pushes_by_record(const RequestState &c) const
{
	int before = 0;
	for (int x : directory.holders(shard)) {
		auto p = c.heard.peers.find(x);
		before += x < id && there(x) && p != c.heard.peers.end() && p->second.attempt == c.attempt && p->second.usable;
	}
	return before < set.pushers;
}

// M47: what this node sends leaves its link up one message after another (a multicast once); it
// reckons when the link is free, at its link's rate
uint64_t NodeProtocol::link_ns(uint64_t bytes) const
{
	return (uint64_t)((bytes + sizeof(MsgHeader)) * 8.0 / (set.link_mbit * 1e6) * 1e9);
}

void NodeProtocol::on_link(size_t bytes)
{
	up_free = std::max(up_free, now) + link_ns(bytes);
}

// a value's bytes: the step's tokens as this node knows them (the step it computes; the request's
// division; past the prompt, one; a prompt's step it knows no more of: a whole chunk, the most)
uint64_t NodeProtocol::value_bytes(const RequestState &c, const Name &n) const
{
	uint64_t T;
	if (c.computing.on && n.step == c.computing.step && c.computing.T > 0)
		T = (uint64_t)c.computing.T;
	else if (c.known.has_req && c.known.div.M() > 0)
		T = n.step < c.known.div.M() ? (uint64_t)c.known.div.T(n.step) : 1;
	else
		T = c.known.M > 0 && n.step >= c.known.M ? 1 : (uint64_t)set.chunk_len;
	if (n.kind == V_PARTIAL || n.kind == V_SUM)
		return T * (uint64_t)set.partial_bytes;
	if (n.kind == V_HIDDEN)
		return T * (uint64_t)set.hidden_bytes;
	return 4;
}

// How much longer than the wait the values waited for may take to come (M47, W): their bytes on
// this node's link down, and the most a node that pushes one of them sends of it one after another
// on its link up (a partial sum once, to the stage, and once to each node of the stage under another
// switch; what the stage before hands on, to each node of this shard: its directory says how many
// those are).
uint64_t NodeProtocol::on_the_way(const RequestState &c) const
{
	uint64_t down = 0, up = 0;
	for (const Name &n : c.wait.block) {
		if (n.kind != V_PARTIAL && n.kind != V_HIDDEN)
			continue;
		const uint64_t b = value_bytes(c, n);
		uint64_t fan = 1;
		if (n.kind == V_HIDDEN)
			fan += directory.holders(shard).size();
		else if (switches && n.at >= 0 && n.at < lay.S)
			fan = partial_fan(n.at);
		down += b;
		up = std::max(up, fan * b);
	}
	return down || up ? link_ns(down) + link_ns(up) : 0;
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

// the most a node of shard q sends of a partial sum one after another on its link up: once to the stage
// (when a node of it is under its switch), and once to each node of the stage under another, this node
// among them (it waits for the partial sum: it is on the stage; its directory does not have itself)
uint64_t NodeProtocol::partial_fan(int q) const
{
	uint64_t most = 1;
	std::vector<int> away;
	for (int x : directory.holders(q)) {
		away.clear();
		const bool near = near_and_away(x, q, away), me = switch_of(id) != switch_of(x);
		most = std::max<uint64_t>(most, (near || !me ? 1 : 0) + away.size() + (me ? 1 : 0));
	}
	return most;
}

// M47, R: a value sent to a node is not sent to it again before it should be there: when it leaves
// this node's link up, the wait, and the time it takes on the node's link down behind the same
// all-reduce's other partial sums
bool NodeProtocol::in_flight(const Value &v, int x) const
{
	auto a = v.sent.find(x);
	if (a != v.sent.end() && now < a->second)
		return true;
	a = v.sent.find(-1);	// the multicast: only to the nodes under this node's switch
	return a != v.sent.end() && now < a->second && (!switches || switch_of(x) == switch_of(id));
}

void NodeProtocol::gone_to(Value &v, int x)
{
	v.sent[x] = up_free + lay.ns(set.partial_timeout_ms) + link_ns(v.data.size() * (uint64_t)lay.P);
}

// an all-reduce's partial sum: to the stage (multicast, in pieces when too large for one datagram: pieces.h), and
// the same datagrams to each node of the stage under another switch; what the stage hands on: to the nodes of
// this rank in the next stage
void NodeProtocol::push(RequestState &c, const Name &n, Value &v)
{
	if (!pusher(c))
		return;
	Msg m = value_msg(c, n, v);
	const int g = lay.stage(shard), k = lay.rank(shard);
	const bool by_rule_l = !pushes_by_record(c);
	auto sent = [&] { count_push(by_rule_l, m.data.size()); };
	// M47: only to the nodes still there (a node not heard from pulls what it lacks)
	auto skip = [&](int x) { return set.push_there && !there(x); };
	if (n.kind == V_HIDDEN) {
		for (int x : directory.holders(lay.shard(g + 1, k))) {
			if (skip(x))
				continue;
			sent();
			to(x, Msg(m), true);
			gone_to(v, x);
		}
	} else {
		std::vector<int> away;
		const bool near = !switches || near_and_away(id, shard, away);
		const size_t bytes = m.data.size();
		std::vector<Msg> ps = pieces_of(std::move(m), (size_t)set.multicast_max);
		if (near) {
			count_push(by_rule_l, bytes);
			for (Msg &p : ps) {
				on_link(p.data.size());
				net.multicast(away.empty() ? std::move(p) : Msg(p));
			}
			gone_to(v, -1);
		}
		for (int x : away) {
			if (skip(x))
				continue;
			count_push(by_rule_l, bytes);
			counts.pushed_away++;
			counts.pushed_away_bytes += bytes;
			for (const Msg &p : ps) {
				on_link(p.data.size());
				net.datagram(x, Msg(p));
			}
			gone_to(v, x);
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
// tell the request's clients
void NodeProtocol::push_token(RequestState &c, int32_t step)
{
	auto it = c.kept.ys.find(step);
	if (it == c.kept.ys.end() || !pusher(c))
		return;
	const Msg m = token_msg(c, step, it->second);
	const bool by_rule_l = !pushes_by_record(c);
	if (lay.last_stage(shard) && lay.G > 1)
		for (int x : directory.holders(lay.shard(0, lay.rank(shard)))) {
			count_push(by_rule_l, m.data.size());
			to(x, Msg(m), false);
		}
	if (!lay.last_stage(shard) && !lay.first_stage(shard))
		return;
	for (const auto &[cl, t] : c.clients.heard)
		if (now - t <= lay.ns(set.gone_ms) && it->second.token != NO_TOKEN) {
			count_push(by_rule_l, m.data.size());
			to(cl, Msg(m), false);
		}
}
