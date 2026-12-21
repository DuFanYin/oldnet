// Delivery: the transport (transport.h). Every message leaves through to(): to one endpoint, saying whether this node hears it;
// a question also through third nodes when this node has not heard from the one it asks, or that one has not said it
// hears this node (relay.h), and an answer back the way its question came (answer); one passed on to another node
// through this one (relay_msg). A value larger than a datagram goes in pieces (pieces.h), to a node alone with its
// parity after them, to several in turn; a checkpoint's or a KV cache's pieces wait for the link up and leave at
// its pace, behind everything else (in flight, node_kv_cache.cpp).
#include "protocol/node/delivery/transport.h"

#include <format>
#include <algorithm>

#include "protocol/pieces.h"
#include "protocol/relay.h"


namespace protocol {

Msg Transport::msg(MsgKind k, const RequestTag &tag) const
{
	Msg m = make_msg(k, tag.request_id, 0, 0, 0);
	m.h.attempt = tag.attempt;
	m.h.src = id;
	m.h.from = shard;
	m.h.age = tag.coordinator_age;
	return m;
}

// Whatever leaves this node says it is from this node, one passed on too: the receiver answers a question through the
// node that passed it on (answer), and a runtime learns a coordinator's address from the datagrams that say they are
// from it, and from what a node passes on from it, which carries the address (relayed_from; runtime/endpoint.cpp). It
// says too whether this node hears the receiver (the receiver's relay_due, Contact::hears_back).
void Transport::stamp(int n, MsgHeader &h, uint64_t now)
{
	h.src = id;
	set_heard(h, contacts.hears(n, now));
	contacts.sent_to(n, now);
}

// one datagram (it may be lost: whoever needs what it says asks again), in lane now of the link up; what may go
// now goes at once
void Transport::to(int n, Msg &&m)
{
	if (n == id || n < 0)
		return;
	stamp(n, m.h, clock.now());
	up.put(net, n, std::move(m));
}

// The one node through which a large answer to endpoint n also goes, in pieces, across a one-way fault:
// the first a question to n goes through (relays), in the order every asker asks in (protocol/order.h). -1: none
// there.
int Transport::relay_for(int n)
{
	const std::vector<int> v = relays(n, 1);
	return v.empty() ? -1 : v[0];
}

// the nodes to ask through: up to `most` of those heard lately that can hear n, those known to hear n first (relays_to):
// of a node, those on the shards next to its (on none: next to its home); of a coordinator, which polls every node, those
// next to this node's. What this node has of a coordinator is in its contacts (Contacts::of), and a coordinator is on no
// shard
std::vector<int> Transport::relays(int n, int most)
{
	const uint64_t now = clock.now();
	const int32_t of = layout.is_node(n) ? directory[n].shard : shard;
	const std::vector<int> near = directory.neighbours(of >= 0 ? of : layout.home(layout.is_node(n) ? n : id));
	auto contact = [this](int x) -> const Contact & { return contacts.of(x); };
	return relays_to(layout, set, id, n, now, most, near, contact, [this](int x) { return layout.is_node(x) ? directory[x].shard : -1; });
}

// does a question to endpoint n also go through others: Contact::relay_due, with whether this node takes it to be alive
// (a coordinator is while heard from within Settings::failure_timeout_ms)
bool Transport::relay_due_to(int n)
{
	return contacts.relay_due(n, clock.now());
}

// a question to endpoint n, a node or a coordinator (Contacts::asked: the time to hear from it begins); through others
// too when relay_due_to says so
void Transport::ask_to(int n, Msg &&m)
{
	if (n == id || n < 0)
		return;
	if (relay_due_to(n))
		for (int r : relays(n, set.relays))
			to(r, relay_wrap(msg(MsgKind::relay), n, m));
	contacts.asked(n, true, clock.now());
	to(n, std::move(m));
}

// An answer to a question: the way the question came, or directly and through others too (answer_route, relay.h)
void Transport::answer(const ReturnPath &asker, Msg &&m)
{
	const AnswerRoute w = answer_route(asker, set, [this](int n) { return contacts.unheard_long(n, clock.now()); });
	if (w.others)
		for (int r : relays(asker.src, set.relays))
			to(r, relay_wrap(msg(MsgKind::relay), asker.src, m));
	to(w.to, w.wrapped ? relay_wrap(msg(MsgKind::relay), asker.src, m) : std::move(m));
}

// A value in pieces (run) to the node that pulled it, the way its pull came: back through the node that passed the pull
// on (asker.via), each piece passed on as a datagram (relay_pieces); else straight, and across a one-way fault (the asker
// does not hear this node, as it shows: what goes straight may not arrive) through one other node too (relay_for). Straight, its bytes read in place
// (send_run). The bytes sent to the node (not those of the copy through another), and how many pieces
size_t Transport::answer_run(const ReturnPath &asker, const PieceRun &run, size_t *pieces)
{
	if (!asker.straight() && set.relay) {
		const std::vector<Msg> ps = run.msgs();
		*pieces = ps.size();
		return relay_pieces(asker.via, asker.src, ps);
	}
	if (set.relay && contacts.unheard_long(asker.src, clock.now()))
		if (const int r = relay_for(asker.src); r >= 0)
			relay_pieces(r, asker.src, run.msgs());
	return send_run(asker.src, run, pieces);
}

// An ask of node x for pieces, the way they come: through the node that passes them on (via; the giver answers the way
// the ask came), or straight: one copy of the ask and of its answer
void Transport::ask_via(int via, int x, Msg &&m)
{
	const bool through = via >= 0 && via != x && set.relay;
	contacts.asked(x, !through, clock.now());
	if (through)
		to(via, relay_wrap(msg(MsgKind::relay), x, m));
	else
		to(x, std::move(m));
}

// a message to pass on (it leaves as this node's: Transport::to), or one passed on to this node: true, inner the
// message it held, which the node takes as if its sender had sent it here, answered through the node that passed it
// on (message). A checkpoint's or a KV cache's pieces passed on go behind what else this node sends, as its own
// would (In flight, node_kv_cache.cpp): at once, a window of them would hold up this node's values.
bool Transport::relay_msg(Msg &m, Msg &inner)
{
	if (!set.relay)
		return false;
	const int dst = relay_header(m.h).to;
	if (dst != id) {
		const MsgKind k = relayed_kind(m);
		if (k == MsgKind::checkpoint || k == MsgKind::kv_cache) {
			stamp(dst, m.h, clock.now());
			up.add(net, BulkId{ m.h.request_id, ValueName{}, dst }, dst, std::move(m));
			return false;
		}
		to(dst, std::move(m));
		return false;
	}
	return relay_unwrap(m, inner);
}

// A value's datagrams (r) to node x, from this node, saying whether it hears x, in lane now of the link up (its bytes
// shared, not copied); the bytes of data sent (and how many datagrams: pieces)
size_t Transport::send_run(int x, PieceRun r, size_t *pieces)
{
	const uint64_t now = clock.now();
	if (layout.is_node(x))
		contacts.sent_to(x, now);
	r.h.src = id;
	set_heard(r.h, contacts.hears(x, now));	// heard from directly within the last two poll periods
	size_t bytes = 0, n = 0;
	r.each([&](const MsgHeader &, const char *, size_t k) {
		bytes += k;
		n++;
	});
	if (pieces)
		*pieces = n;
	up.put_run(net, x, r);
	return bytes;
}

size_t Transport::send_these(int x, std::vector<Msg> &&ps)
{
	const uint64_t now = clock.now();
	const bool heard = contacts.hears(x, now);	// heard from directly within the last two poll periods
	if (layout.is_node(x))
		contacts.sent_to(x, now);
	size_t bytes = 0;
	for (Msg &p : ps) {
		p.h.src = id;
		set_heard(p.h, heard);
		bytes += p.data.size();
		up.put(net, x, std::move(p));
	}
	return bytes;
}

// Pieces to node x through node r, which passes each on as it came, a datagram (Transport::to): each in a MsgKind::relay
// of its own, the piece and its header within an IP packet. A piece lost on the way is pulled by piece, as one sent
// straight is (Pull). The bytes of data sent.
size_t Transport::relay_pieces(int r, int x, const std::vector<Msg> &ps)
{
	const bool heard = contacts.hears(x, clock.now());	// heard from directly within the last two poll periods
	size_t bytes = 0;
	for (Msg p : ps) {
		p.h.src = id;
		set_heard(p.h, heard);
		bytes += p.data.size();
		to(r, relay_wrap(msg(MsgKind::relay), x, p));
	}
	return bytes;
}

// In flight: a checkpoint or a KV cache to node x (g), after everything that waits for this node's link up (a
// pushed copy, Where: behind all but the copies begun after it, Uplink::add): its pieces that w wants, or
// unasked (w none: a push, a KV cache given, the answer to a pull of the whole) its first ones, as many as a millisecond
// of this node's link takes (burst_pieces): x asks the rest at its own pace (BulkPacing::ask_pieces). Each piece a
// datagram: through the node a pull came through, wrapped, as any answer given at once goes (answer); else straight to
// x, and also through another node when x is not heard directly, but not a pushed copy: no one asked for it. Of a
// message of header h and `data`, only the bytes of the pieces sent copied. A piece w wants that waits here still for x
// is not queued again (waiting: one did): x asked again only because nothing came for a while, and is told it is
// coming (pull_msg). Queued only: the event lets them go at its end (Node::Event). Returns the bytes of data sent.
size_t Transport::send_given(const BulkId &g, int through, const MsgHeader &h, const std::vector<char> &data, const PullItem *w,
				bool *waiting)
{
	const uint64_t now = clock.now();
	const int x = std::get<2>(g);
	PullItem left;
	w = up.begin(now, g, (int)pieces_in(data.size(), (size_t)link.piece_max()), w, left, waiting);
	size_t bytes = 0;
	auto add = [&](int dst, Msg &&a, size_t data, int piece) {
		bytes += data;
		stamp(dst, a.h, now);
		up.add(net, g, dst, std::move(a), piece);
	};
	auto index = [](const Msg &p) { return p.h.part ? (int)(p.h.part & 0xffff) : -1; };
	PullItem first;
	if (!w) {
		first.name = std::get<1>(g);
		first.how = PullMode::these;
		first.count = (uint16_t)std::min<size_t>(pieces_in(data.size(), (size_t)link.piece_max()), 0xffff);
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
	if (data.size() <= (size_t)link.piece_max()) {		// one datagram, as it is
		ps.push_back(whole());
		ps.back().h.part = 0;
	} else
		ps = pieces_of(h, data, (size_t)link.piece_max(), w ? w : &first);
	if (ps.empty()) {	// none of it wanted, or more pieces than a value can have (0xffff): none of it can go
				// (runtime/node/budget.h refuses a plan whose checkpoints would be)
		if (pieces_in(data.size(), (size_t)link.piece_max()) > 0xffff)
			net.log(std::format("a value of {} bytes is more than {} pieces: not sent", data.size(), 0xffff));
		return 0;
	}
	auto wrapped = [&](int r) {
		for (const Msg &p : ps)
			add(r, relay_wrap(msg(MsgKind::relay), x, p), p.data.size(), index(p));
	};
	if (through >= 0 && through != x && set.relay)
		wrapped(through);
	else {
		if (!up.pushed(g) && set.relay && contacts.unheard_long(x, clock.now()))	// through one other node too, as a value is
			if (const int r = relay_for(x); r >= 0)
				wrapped(r);
		for (Msg &p : ps) {
			const int i = index(p);
			add(x, std::move(p), p.data.size(), i);
		}
	}
	return bytes;
}

// In flight: what may go now of what waits for the device's link up goes (Uplink::pace), at an event's ends (Node::Event,
// Coordinator's, Requester's: nothing on the way); it asks to be woken when more may (NodeNetwork::wake_at)
void Transport::pace()
{
	if (const uint64_t w = up.pace(clock.now()))
		net.wake_at(w);
}

}	// namespace protocol
