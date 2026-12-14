// The push feature: what a node computes is sent at once to the nodes that will need it, so that they
// do not have to pull. A hint, not a decision: two nodes that both push send the same bits twice; if
// none pushes, the value is pulled by name. Left out altogether, every request still
// completes, slower. A value larger than a datagram goes in pieces (pieces.h); to a node that it goes to from this
// node alone, with its parity after them (parity_to).
//
// One node of a shard pushes each value (Settings::pushers; a slice two: pushers_of): of those the evidence shows
// furthest along, its partial sums (their slices, its slices of the sums) the lowest-numbered, what its stage hands
// on the highest-numbered (pushes_by_record). In several domains (Layout) a value goes to the takers of each domain
// from the shard's pusher in that domain (a multicast reaches its domain only), and from the shard's pusher where
// the shard has none: the one rule (pushes_to) by which the pushers push and the takers wait.
// Pushing is what costs when every node of a shard computes: each more pusher is as many more partial sums
// on every link of the stage. The others compute all the same and push
// only where shown that the pushes are not arriving (rule L): a node that pulls a value this node computed
// a while ago, having none of it and having waited for it since before it should have come, is pushed to
// by this node too for the next two poll periods, it alone; when most of the nodes that take a value are,
// this node pushes it as the pusher does. By then the records say who is the lowest.
#include <algorithm>
#include <climits>

#include "protocol/node.h"

// Node x pushes what its shard makes, by the evidence this node has (of itself: its own state): an all-reduce's
// partial sums and the tokens, when it is one of the lowest-numbered Settings::pushers nodes of its shard whose
// records say usable and that are not behind; what the stage hands on and the checkpoints (output), when it is
// one of the highest-numbered as many. A shard with one such node: it pushes everything, as before; with two, the
// stage's all-reduces do not wait on a link up that carries the stage's output to the next stage's nodes, nor
// a checkpoint, and the other node's link up is used. At an attempt's start, before a node's record of it came, a
// node the load's records say is ready on the shard counts as usable for two poll periods (each node taking part
// tells its record within one): else each would take itself for the only one, and push. In a domain (domain, not
// -1): of the nodes of the shard in it.
// Behind, a node that would push late, so that the nodes that take what it pushes would wait for nothing:
// - more than a step short of another (one that ran again after being stopped). Steps are compared as of one
//   time, as a node's steps done only grow: a record with this node's own step done when it was taken, or with a
//   record taken no later; this node's own step now with any record. A record is told once a poll period, and
//   while the nodes go together it is as many steps short of what they have done since as the steps done in
//   between, several when steps are short: compared with what is newer, every node would take the others for
//   ones catching up, and each would push;
// - catching up (catching_up), while another is not: it took a state, so it starts from a step its shard has
//   passed. An input pulled whole is no such evidence: it shows that the input's push did not come (a cut from its
//   pusher makes a node pull every input whole, level with the others or ahead; a pusher gone makes every taker
//   pull it). Behind by less than a step is not judged otherwise.
// No message more when nothing fails: what tells of a node catching up goes only after a fault.
bool NodeProtocol::pushes_by_record(const RequestState &c, int x, bool output, int most, int domain) const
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
	auto in = [&](int y) { return domain < 0 || lay.domain_of(y) == domain; };
	std::vector<int> on;	// the others usable on q (in the domain)
	if (q == shard && x != id && usable(c) && in(id))
		on.push_back(id);
	const bool young = now - c.t_attempt < 2 * ms_ns(set.poll_ms);
	auto candidate = [&](int y) {	// its record usable and renewed, or none yet at the start
		const Peer *p = record(y);
		return p ? p->usable && now - p->at <= 5 * ms_ns(set.poll_ms) / 2 : young && there(y);
	};
	if (x != id && !candidate(x))	// not a candidate itself
		return false;
	for (int y : directory.holders(q))
		if (y != x && y != id && candidate(y) && in(y))
			on.push_back(y);
	const bool some_level = !catching_up(c, x) || std::any_of(on.begin(), on.end(), [&](int y) { return !catching_up(c, y); });
	auto behind = [&](int a) {
		if (some_level && catching_up(c, a))
			return true;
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
	return (output ? after : before) < (most < 0 ? set.pushers : most);
}

// How many nodes of a shard push value n: Settings::pushers, and a slice (of a partial sum or of the sum) from two
// at least. A slice is the last thing its sender sends in its round (in a decode step its one datagram): nothing
// after it from that sender shows it lost in time (the sender's next datagram is its slice of the sum, which waits
// for every slice of its own rank, or the next all-reduce's, a compute segment later), so a slice lost is found
// only once the link is quiet, and a round waits on the slowest of its senders. From two nodes a slice is lost only
// when both copies are; a node's link down takes twice the slices, still a fraction of the partial sums whole
// (allreduce_link_bytes counts them).
int NodeProtocol::pushers_of(const Name &n) const
{
	return n.slice && set.pushers > 0 ? std::max(set.pushers, 2) : set.pushers;
}

bool NodeProtocol::output_of(const Name &n)
{
	return n.kind == V_HIDDEN || n.kind == V_CHECKPOINT;
}

// Node x pushes value n, which its shard makes, to node y, by the records this node has: x is one of the pushers
// of the shard in y's domain (pushes_by_record, of the shard's nodes there), or the shard has none there and x is
// one of its pushers. With one domain: x is one of the shard's pushers. The pushers push by it, and the takers wait
// by it for a push (pusher_of); x pushes to the takers of its own domain whenever it pushes to any (a shard's pusher
// is one of its domain's).
bool NodeProtocol::pushes_to(const RequestState &c, int x, const Name &n, int y) const
{
	const bool output = output_of(n);
	const int most = pushers_of(n);
	if (!lay.several_domains())
		return pushes_by_record(c, x, output, most);
	const int d = lay.domain_of(y);
	if (lay.domain_of(x) == d)
		return pushes_by_record(c, x, output, most, d);
	if (!pushes_by_record(c, x, output, most))
		return false;
	const int q = x == id ? shard : directory[x].shard;
	auto pushes_there = [&](int z) { return z != x && lay.domain_of(z) == d && pushes_by_record(c, z, output, most, d); };
	if (q == shard && pushes_there(id))
		return false;
	for (int z : directory.holders(q))
		if (z != id && pushes_there(z))
			return false;
	return true;
}

// of the takers, those node x pushes value n to (pushes_to: the same for every taker of a domain)
std::vector<int> NodeProtocol::pushed_by(const RequestState &c, int x, const Name &n, const std::vector<int> &takers) const
{
	if (!lay.several_domains())
		return pushes_by_record(c, x, output_of(n), pushers_of(n)) ? takers : std::vector<int>{};
	std::map<int, bool> by;	// by domain
	std::vector<int> out;
	for (int y : takers) {
		auto k = by.find(lay.domain_of(y));
		if (k == by.end())
			k = by.emplace(lay.domain_of(y), pushes_to(c, x, n, y)).first;
		if (k->second)
			out.push_back(y);
	}
	return out;
}

// node x pushes what its shard makes (output: what the stage hands on, the checkpoints), to the takers of its domain
// at least: a node that is busy so, its link up carrying that
bool NodeProtocol::pushes_here(const RequestState &c, int x, bool output) const
{
	return pushes_by_record(c, x, output, -1, lay.several_domains() ? lay.domain_of(x) : -1);
}

// Node x is catching up: it took a state, and has not begun a step since whose input came other than pulled whole,
// or has and its record has not said so yet. This node knows it of itself at once; of another node by its latest
// record, and by its asking this node for a state, until a record of it taken later says otherwise.
bool NodeProtocol::catching_up(const RequestState &c, int x) const
{
	if (x == id)
		return c.lag.on;
	auto p = c.heard.peers.find(x);
	const bool rec = p != c.heard.peers.end() && p->second.attempt == c.attempt;
	if (rec && p->second.catching)
		return true;
	auto s = c.heard.state_asked.find(x);
	return s != c.heard.state_asked.end() && (!rec || p->second.at <= s->second);
}

// This node begins to catch up (it took a state): its neighbours are told its record at once, so that another node
// of its shard pushes in its place. Only after a fault: a node that keeps its state never begins to.
void NodeProtocol::lag_begins(RequestState &c)
{
	c.lag.caught = false;
	if (c.lag.on)
		return;
	c.lag.on = true;
	counts.caught_behind++;
	tell(REC_PERIODIC, directory.neighbours(shard));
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
	const uint64_t due = born + ms_ns(set.trip_ms) + (uint64_t)((double)bytes * 8e3 / set.trip_mbit);
	if (now <= due || sent_there)
		return;
	if (waited_ms >= 0 && now - std::min<uint64_t>(now, (uint64_t)waited_ms * 1000000) > due)
		return;
	uint64_t &until = c.kept.push_to[src];
	counts.rule_l_times += now >= until;
	until = now + 2 * ms_ns(set.poll_ms);
}

// A multicast reaches one domain (Layout: the access switches do not route it, docs/emulator.md): a partial sum
// multicast reaches only the nodes of the stage in the sender's domain, and each of the others gets a copy of
// its own, in the same datagrams. One domain (as before them) changes nothing.
//
// Node x on shard q, a multicast to stage g: the nodes of g's shards (but q) in another domain than x's (into away),
// and whether one is in x's: one the directory has, or one whose home shard is on the stage (early on the
// directory may not have them yet)
bool NodeProtocol::near_and_away(int x, int q, int g, std::vector<int> &away) const
{
	const int d = lay.domain_of(x);
	bool near = lay.homes_in(d, g) > (lay.stage(lay.home(x)) == g ? 1 : 0);
	for (int r = 0; r < lay.P; r++) {
		if (lay.shard(g, r) == q)
			continue;
		for (int y : directory.holders(lay.shard(g, r)))
			if (y == x)
				continue;
			else if (lay.domain_of(y) == d)
				near = true;
			else
				away.push_back(y);
	}
	return near;
}

// Among the nodes a value went to (Value::sent, pushed), a multicast to stage g: -1 - g. Node x's stage's: the
// multicast that reaches it (x on the shard the directory has, or its home shard: early on the directory may not
// have it yet; INT_MIN: x is no node)
static int mc_key(int g)
{
	return -1 - g;
}
int NodeProtocol::mc_of(int x) const
{
	if (x < 0 || x >= lay.N)
		return INT_MIN;
	const int32_t q = x == id ? shard : directory[x].shard >= 0 ? directory[x].shard : lay.home(x);
	return q >= 0 ? mc_key(lay.stage(q)) : INT_MIN;
}

// A value sent to a node is on its way until it has left this node's link up (as this node reckons it): it is
// not sent to that node again before. After that, the node it went to judges by its own link what came (R4).
bool NodeProtocol::in_flight(const Value &v, int x) const
{
	auto a = v.sent.find(x);
	if (a != v.sent.end() && now < a->second)
		return true;
	a = v.sent.find(mc_of(x));	// the multicast to its stage
	return a != v.sent.end() && now < a->second && lay.multicast_reaches(id, x);
}

// this node's push of the value went to x (by itself, or the multicast to its stage), not an answer to it
bool NodeProtocol::sent_there(const Value &v, int x) const
{
	return v.pushed.count(x) || (v.pushed.count(mc_of(x)) && lay.multicast_reaches(id, x));
}

void NodeProtocol::gone_to(Value &v, int x)
{
	v.sent[x] = up.free_at();
}

// A value to node x in pieces (those w wants, when given; one datagram when it fits), each as NodeProtocol::to
// sends a datagram; the bytes of data sent
size_t NodeProtocol::send_pieces(int x, const Msg &m, const Want *w, size_t *pieces)
{
	std::vector<Msg> ps = pieces_of(Msg(m), (size_t)link.datagram_max, w);
	if (pieces)
		*pieces = ps.size();
	return send_these(x, std::move(ps));
}

size_t NodeProtocol::send_these(int x, std::vector<Msg> &&ps)
{
	const uint16_t heard = hears(x) ? HEARD : 0;
	if (x < lay.N)
		directory.contact(x).sent_to(now);
	size_t bytes = 0;
	for (Msg &p : ps) {
		p.h.src = id;
		p.h.flags = (uint16_t)((p.h.flags & ~HEARD) | heard);
		up.sent(now, p.data.size());
		bytes += p.data.size();
	}
	net.datagrams_to(x, std::move(ps));
	return bytes;
}

// Pieces to node x through node r, which passes each on as it came, a datagram (NodeProtocol::to): each in a K_RELAY
// of its own, the piece and its header within an IP packet. A piece lost on the way is pulled by piece, as one sent
// straight is (R4). The bytes of data sent.
size_t NodeProtocol::relay_pieces(int r, int x, const std::vector<Msg> &ps)
{
	const uint16_t heard = hears(x) ? HEARD : 0;
	size_t bytes = 0;
	for (Msg p : ps) {
		p.h.src = id;
		p.h.flags = (uint16_t)((p.h.flags & ~HEARD) | heard);
		bytes += p.data.size();
		to(r, relay_wrap(msg(K_RELAY), x, p), false);
	}
	return bytes;
}

// Values in pieces to several nodes one after another (what a stage hands on, the slices of a partial sum): the
// first piece to each of them first, saying (IN_TURN, aux: 1 + milliseconds) when all of it to that node (the rest,
// and its parity) will have left this node's link up, then the rest to each in turn, then the parity to each it goes
// to with its parity (parity_to).
// A node that waits for it knows it is on its way, behind what goes before it on this node's link,
// and does not take it for lost meanwhile: nothing else of this node's could tell it in time, as it would wait on the
// same link (R4).
void NodeProtocol::send_in_turn(const std::vector<InTurn> &to)
{
	std::vector<std::vector<Msg>> ps;
	for (const InTurn &i : to)
		ps.push_back(pieces_of(Msg(*i.m), (size_t)link.datagram_max));
	std::vector<std::pair<size_t, Msg>> parities;	// the parity to each it goes to with one
	for (size_t i = 0; i < to.size(); i++)
		if (to[i].parity)
			parities.emplace_back(i, parity_of(ps[i], (size_t)link.datagram_max));
	auto send_parities = [&] {
		for (auto &[i, p] : parities)
			send_these(to[i].to, std::vector<Msg>(1, std::move(p)));
	};
	if (to.size() < 2) {
		for (size_t i = 0; i < to.size(); i++)
			send_these(to[i].to, std::move(ps[i]));
		send_parities();
		return;
	}
	// when all of it to each will have left this node's link up: its rest, then its parity after everyone's rest
	uint64_t t = std::max(up.free_at(), now);
	for (const std::vector<Msg> &p : ps)
		t += link.ns(p[0].data.size());
	std::vector<uint64_t> until(to.size());
	for (size_t i = 0; i < to.size(); i++) {
		for (size_t k = 1; k < ps[i].size(); k++)
			t += link.ns(ps[i][k].data.size());
		until[i] = t;
	}
	for (const auto &[i, p] : parities)
		until[i] = t += link.ns(p.data.size());
	for (size_t i = 0; i < to.size(); i++) {
		std::vector<Msg> first(1, ps[i][0]);
		if (ps[i].size() > 1) {
			first[0].h.flags |= IN_TURN;
			first[0].h.aux = (int32_t)std::min<uint64_t>((until[i] - now + 999999) / 1000000, INT32_MAX - 1) + 1;
		}
		send_these(to[i].to, std::move(first));
	}
	for (size_t i = 0; i < to.size(); i++)
		if (ps[i].size() > 1)
			send_these(to[i].to, std::vector<Msg>(ps[i].begin() + 1, ps[i].end()));
	send_parities();
}

// Whether node x pushes value n, which its shard makes, to node y with its parity (push_parity): no other node of
// x's shard pushes it to y, by the records this node has (pushes_to, as y judges): the pusher judges so where it
// goes (parity_to), the taker what to wait for (pull_pieces). Nothing after the last piece of a value from its sender
// shows that it was lost (R4), which would be found only once the link is quiet, and a piece lost before it costs a
// pull and its answer: from one node, its parity (parity_of) goes after all else of the push, which shows that
// every piece went, and puts any one piece lost together without a pull (of a value of one datagram, it is the
// datagram again); from two (a slice, pushers_of), the other's is the copy.
bool NodeProtocol::with_parity(const RequestState &c, const Name &n, int x, int y) const
{
	if (!set.push_parity)
		return false;
	for (int z : directory.holders(x == id ? shard : directory[x].shard))
		if (z != x && pushes_to(c, z, n, y))
			return false;
	return true;
}

bool NodeProtocol::parity_to(const RequestState &c, const Name &n, int y) const
{
	return with_parity(c, n, id, y);
}

// value n's message m in pieces, as pushed to node y (to the takers of this node's domain: y = this node), with its
// parity after them where it goes so (parity_to)
std::vector<Msg> NodeProtocol::pushed_pieces(const RequestState &c, const Name &n, const Msg &m, int y) const
{
	std::vector<Msg> ps = pieces_of(Msg(m), (size_t)link.datagram_max);
	if (!ps.empty() && parity_to(c, n, y))
		ps.push_back(parity_of(ps, (size_t)link.datagram_max));
	return ps;
}

// What this node made, to the nodes that take it: an all-reduce's partial sum whole, or this node's slice of its sum,
// to the stage (push_to_stage); the head's partial sum of a stage before the last, to its stage's partner
// (Layout::head_from); what the stage hands on, to the nodes of this rank in the next stage, in turn; the last stage's
// input to the head, to each stage this shard is the partner of, as a partial sum to its stage.
void NodeProtocol::push(RequestState &c, const Name &n, Value &v)
{
	if (set.pushers <= 0)
		return;
	const int g = lay.stage(shard), k = lay.rank(shard);
	if (head_partial(n) && !lay.last_stage(shard)) {
		push_to_shard(c, n, v, lay.head_from(g));
		return;
	}
	if (n.kind == V_HIDDEN && g == lay.G - 1) {
		for (int s = k; s < lay.G - 1; s += lay.P)
			push_to_stage(c, n, v, s);
		return;
	}
	if (n.kind != V_HIDDEN) {
		push_to_stage(c, n, v, g);
		return;
	}
	push_to_shard(c, n, v, lay.shard(g + 1, k));
}

// Value n to the nodes of shard q, in turn (what a stage hands on, a datagram of each value to each node in turn),
// by the pushers to the takers of their domain and those pushed_by gives, and by rule L
void NodeProtocol::push_to_shard(RequestState &c, const Name &n, Value &v, int q)
{
	const std::vector<int> takers = directory.holders(q);
	// as a pusher: to the takers of its own domain (here), to those pushed_by gives
	const bool here = pushes_to(c, id, n, id);
	const std::vector<int> mine = pushed_by(c, id, n, takers);
	const bool by_rule_l = !here && mine.empty();
	bool all = !by_rule_l;
	const std::vector<int> only = push_to(c, takers, all);
	if (!all && only.empty())
		return;
	if (by_rule_l && all)
		counts.pushed_rule_l_all++;
	// to: every taker (rule L: most of them pulled it late), else those it pushes to as a pusher, and rule L's
	std::vector<int> to = by_rule_l && all ? takers : mine;
	for (int x : only)
		if (std::find(to.begin(), to.end(), x) == to.end())
			to.push_back(x);
	const Msg m = value_msg(c, n, v);
	std::vector<int> xs;	// only to the nodes still there (push_there; a node not heard from pulls what it lacks)
	for (int x : to)
		if (!set.push_there || there(x))
			xs.push_back(x);
	std::vector<InTurn> in_turn;
	for (int x : xs)
		in_turn.push_back({ x, &m, parity_to(c, n, x) });
	send_in_turn(in_turn);
	for (int x : xs) {
		count_push(by_rule_l, m.data.size());
		gone_to(v, x);
		v.pushed.insert(x);
	}
	v.out = up.free_at();
}

// Value n to the nodes of stage s's shards (but this node's): to the stage (multicast), and the same pieces to each
// node of it in another domain that this node pushes to (pushes_to). A node that pushes only by rule L sends it to the
// nodes it pushes to, or, most of those that take it being among them, as the pusher.
void NodeProtocol::push_to_stage(RequestState &c, const Name &n, Value &v, int s)
{
	std::vector<int> takers;
	for (int r = 0; r < lay.P; r++)
		if (lay.shard(s, r) != shard)
			for (int x : directory.holders(lay.shard(s, r)))
				takers.push_back(x);
	// as a pusher: to the takers of its own domain (here), to those pushed_by gives
	const bool here = pushes_to(c, id, n, id);
	const std::vector<int> mine = pushed_by(c, id, n, takers);
	const bool by_rule_l = !here && mine.empty();
	bool all = !by_rule_l;
	const std::vector<int> only = push_to(c, takers, all);
	if (!all && only.empty())
		return;
	if (by_rule_l && all)
		counts.pushed_rule_l_all++;
	// to: every taker (rule L: most of them pulled it late), else those it pushes to as a pusher, and rule L's
	std::vector<int> to = by_rule_l && all ? takers : mine;
	for (int x : only)
		if (std::find(to.begin(), to.end(), x) == to.end())
			to.push_back(x);
	const Msg m = value_msg(c, n, v);
	// only to the nodes still there (push_there; a node not heard from pulls what it lacks)
	auto skip = [&](int x) { return set.push_there && !there(x); };
	auto one = [&](int x) {
		count_push(by_rule_l, m.data.size());
		send_these(x, pushed_pieces(c, n, m, x));
		gone_to(v, x);
		v.pushed.insert(x);
	};
	if (!all) {
		for (int x : to)
			if (!skip(x))
				one(x);
	} else {
		std::vector<int> away;
		const bool near = !lay.several_domains() || near_and_away(id, shard, s, away);
		if (near && (here || by_rule_l)) {
			count_push(by_rule_l, m.data.size());
			std::vector<Msg> ps = pushed_pieces(c, n, m, id);
			for (const Msg &p : ps)
				up.sent(now, p.data.size());
			net.multicasts(std::move(ps), s);
			gone_to(v, mc_key(s));
			v.pushed.insert(mc_key(s));
		}
		for (int x : away) {
			if (skip(x) || std::find(to.begin(), to.end(), x) == to.end())
				continue;
			counts.pushed_away++;
			counts.pushed_away_bytes += m.data.size();
			one(x);
		}
	}
	v.out = up.free_at();
}

// A value this node made (kept as v): pushed, and the nodes promised told (keep_promises)
void NodeProtocol::made_value(RequestState &c, const Name &n, Value &v)
{
	push(c, n, v);
	keep_promises(c, n, [&] { return value_msg(c, n, v); }, v.data.size() <= (size_t)link.datagram_max,
		      [&](int x) { return sent_there(v, x); });
}

// A node asked about a value this node makes, before this node made it, while it is on its way to it (its state
// usable, at the step before the one that makes it: computing that step or waiting for its input): told when it is
// made (keep_promises). So the node that asked learns of it when it is made, without asking again and again. A
// promise lapses when the state goes (drop_state) or passes the step without it.
// The head's partial sum of a shard of another stage than the last is of no state: promised by a node that is ready,
// whatever its state, which then pulls the head's input (wanted); it lapses once the last stage has done the step
// (trim_heads).
void NodeProtocol::promise(RequestState &c, const Name &n, int src, bool ask)
{
	const bool heads = !lay.last_stage(shard);	// this node's partial sums of the head are of no state
	if (src >= lay.N || !makes(shard, n) ||
	    (heads && head_partial(n) ? !ready : !usable(c) || c.state.done != n.step - 1 || beyond(c, n)))
		return;
	std::erase_if(c.kept.promised, [&](const auto &p) { return !(heads && head_partial(p.first)) && p.first.step <= c.state.done; });
	bool &a = c.kept.promised[n][src];
	a = a || ask;
}

// The value n is made (msg_of: its message, fits: in a datagram): the nodes promised are told, unless this node's
// push went to them: given it when they asked for it (WANT_ASK) and it fits a datagram, else told that this node has
// it (NAME_HAVE; they pull its pieces from one node). Only a node that waited and asked is told: no message more when
// nothing fails.
void NodeProtocol::keep_promises(RequestState &c, const Name &n, const std::function<Msg()> &msg_of, bool fits,
				 const std::function<bool(int)> &pushed)
{
	auto p = c.kept.promised.find(n);
	if (p == c.kept.promised.end())
		return;
	const std::map<int, bool> askers = std::move(p->second);
	c.kept.promised.erase(p);
	for (const auto &[x, ask] : askers) {
		if (pushed(x))
			continue;
		counts.promises_kept++;
		if (ask && fits) {
			if (n.kind == V_TOKEN)
				answer_via(x, -1, msg_of(), false);
			else
				send_pieces(x, msg_of(), nullptr);
			continue;
		}
		Msg a = msg(K_RECORD, c.id, c.attempt);
		a.h.flags = REC_NO;
		a.h.aux = 1;	// none on its way (NAME_COMING)
		Name said = n;
		said.kind |= NAME_HAVE;
		counter++;
		a.data = pack_record(record(false), { said });
		answer_via(x, -1, std::move(a), false);
	}
}

// An all-reduce's partial sum in slices: each slice to the nodes of the shard of its rank (this node's own rank's it
// adds itself), in turn. By a pusher of partial sums, to the takers it pushes to (pushes_to), or by rule L to the
// nodes it pushes to (to all of a slice's, most of them being among those)
void NodeProtocol::push_slices(RequestState &c, uint32_t allreduce, int32_t step)
{
	if (set.pushers <= 0)
		return;
	const int g = lay.stage(shard), k = lay.rank(shard);
	const bool here = pushes_to(c, id, Name{ V_PARTIAL, (uint8_t)allreduce, shard, step, 1 }, id);
	auto skip = [&](int x) { return set.push_there && !there(x); };
	std::vector<Msg> ms(lay.P);
	std::vector<InTurn> to;
	std::vector<int> of;	// each one's slice
	for (int s = 0; s < lay.P; s++) {
		if (s == k)
			continue;
		const Name n{ V_PARTIAL, (uint8_t)allreduce, shard, step, (uint8_t)(s + 1) };
		const std::vector<int> takers = directory.holders(lay.shard(g, s));
		const std::vector<int> mine = pushed_by(c, id, n, takers);
		const bool pusher = here || !mine.empty();
		bool all = pusher;
		const std::vector<int> only = push_to(c, takers, all);
		if (!all && only.empty())
			continue;
		if (!pusher && all)
			counts.pushed_rule_l_all++;
		ms[s] = value_msg(c, n, c.kept.vals.at(n));
		std::vector<int> xs = !pusher && all ? takers : mine;
		for (int x : only)
			if (std::find(xs.begin(), xs.end(), x) == xs.end())
				xs.push_back(x);
		for (int x : xs)
			if (!skip(x)) {
				to.push_back({ x, &ms[s], parity_to(c, n, x) });
				of.push_back(s);
				count_push(!pusher, ms[s].data.size());
			}
	}
	send_in_turn(to);
	for (size_t i = 0; i < to.size(); i++) {
		Value &v = c.kept.vals.at(Name{ V_PARTIAL, (uint8_t)allreduce, shard, step, (uint8_t)(of[i] + 1) });
		gone_to(v, to[i].to);
		v.pushed.insert(to[i].to);
		v.out = up.free_at();
	}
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
	if (it == c.kept.ys.end())
		return;
	std::vector<int> takers;
	if (lay.last_stage(shard) && lay.G > 1)
		takers = directory.holders(lay.shard(0, lay.rank(shard)));
	if ((lay.last_stage(shard) || lay.first_stage(shard)) && it->second.token != NO_TOKEN)
		for (const auto &[cl, t] : c.clients.heard)
			if (now - t <= ms_ns(set.gone_ms))
				takers.push_back(cl);
	const Name t{ V_TOKEN, 0, 0, step };
	const bool here = set.pushers > 0 && pushes_to(c, id, t, id);
	const std::vector<int> mine = set.pushers > 0 ? pushed_by(c, id, t, takers) : std::vector<int>{};
	const bool by_rule_l = !here && mine.empty();
	bool all = !by_rule_l;
	const std::vector<int> only = set.pushers > 0 ? push_to(c, takers, all) : std::vector<int>{};
	const Msg m = token_msg(c, step, it->second);
	std::vector<int> to_these = by_rule_l && all ? takers : mine;	// as push() has them
	for (int x : only)
		if (std::find(to_these.begin(), to_these.end(), x) == to_these.end())
			to_these.push_back(x);
	for (int x : to_these) {
		count_push(by_rule_l, m.data.size());
		to(x, Msg(m), false);
	}
	for (int x : to_these)	// its parity, after all, where it goes with one: its one datagram again
		if (parity_to(c, t, x))
			to(x, Msg(m), false);
	keep_promises(c, t, [&] { return m; }, true,
		      [&](int x) { return std::find(to_these.begin(), to_these.end(), x) != to_these.end(); });
}
