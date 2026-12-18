// Getting there (transport.h). Every message leaves through to(): to one endpoint, saying whether this node hears it;
// a question also through third nodes when this node has not heard from the one it asks, or that one has not said it
// hears this node (relay.h), and an answer back the way its question came (answer); one passed on to another node
// through this one (relay_msg). A value larger than a datagram goes in pieces (pieces.h), to a node alone with its
// parity after them, to several in turn; a checkpoint's or a KV cache's pieces wait for the link up and leave at
// its pace, behind everything else (in flight, node_states.cpp).
#include "protocol/node/delivery/transport.h"

#include <algorithm>

#include "protocol/pieces.h"
#include "protocol/relay.h"


namespace protocol {

Msg Transport::msg(MsgKind k, uint32_t req, uint64_t attempt, uint16_t coordinator_age) const
{
	Msg m = make_msg(k, req, 0, 0, 0);
	m.h.attempt = attempt;
	m.h.src = id;
	m.h.from = shard;
	m.h.age = coordinator_age;
	return m;
}

// small messages go as datagrams (they may be lost: whoever needs something asks again), large ones
// reliably. Whatever leaves this node says it is from this node, one passed on too: the receiver
// answers a question through the node that passed it on (answer), and a runtime learns a
// coordinator's address from the datagrams that say they are from it, and from what a node passes on from
// it, which carries the address (relayed_from; runtime/endpoint.cpp). It says too whether this node
// hears the receiver (the receiver's relay_due).
void Transport::to(int n, Msg &&m, bool reliable)
{
	const uint64_t now = clock.now();
	if (n == id || n < 0)
		return;
	m.h.src = id;
	set_heard(m.h, hears(n));
	contacts.sent_to(n, now);
	up.sent(now, m.data.size());
	// a MsgKind::relay of a datagram (a value's piece, to be passed on: relay_pieces) is one too, its header more
	const size_t most = (size_t)link.datagram_max + (m.h.type == MsgKind::relay ? sizeof(MsgHeader) : 0);
	if (reliable || m.data.size() > most)
		net.send(n, std::move(m));
	else
		net.datagram(n, std::move(m));
}

// The one node through which a large answer to endpoint n also goes, in pieces, across a one-way fault (relay_due_to):
// the first a question to n goes through (relays), in the order every asker asks in (protocol/order.h). -1: none
// there.
int Transport::relay_for(int n)
{
	const std::vector<int> v = relays(n, 1);
	return v.empty() ? -1 : v[0];
}

// endpoint n heard from directly within the last two poll periods
bool Transport::hears(int n) const
{
	const uint64_t now = clock.now();
	return contacts.hears(n, now);
}

// the nodes to ask through: up to `most` of those heard lately, those known to hear n first (relays_to). n is a
// node or a coordinator: what this node has of a coordinator is in its contacts (Contacts::of), and a coordinator is on no shard
std::vector<int> Transport::relays(int n, int most)
{
	const uint64_t now = clock.now();
	auto contact = [this](int x) -> const Contact & { return contacts.of(x); };
	return relays_to(layout, set, id, n, now, most, contact, [this](int x) { return layout.is_node(x) ? directory[x].shard : -1; });
}

// does a question to endpoint n also go through others: Contact::relay_due, with what the directory has of a node,
// or what this node heard of a coordinator (a coordinator is alive while heard from within Settings::failure_timeout_ms, as a
// node is)
bool Transport::relay_due_to(int n)
{
	const uint64_t now = clock.now();
	return contacts.relay_due(n, now, clock.started().value_or(now));
}

// a question to endpoint n, a node or a coordinator; through others too when relay_due_to says so
void Transport::ask_to(int n, Msg &&m)
{
	if (n == id || n < 0)
		return;
	if (relay_due_to(n))
		for (int r : relays(n, set.relays))
			to(r, relay_wrap(msg(MsgKind::relay), n, m), false);
	to(n, std::move(m), false);
}

// An answer to a question: the way the question came, or directly and through others too (answer_route, relay.h)
void Transport::answer(const ReturnPath &asker, Msg &&m, bool reliable)
{
	const AnswerRoute w = answer_route(asker, set, [this](int n) { return relay_due_to(n); });
	if (w.others)
		for (int r : relays(asker.src, set.relays))
			to(r, relay_wrap(msg(MsgKind::relay), asker.src, m), reliable);
	to(w.to, w.wrapped ? relay_wrap(msg(MsgKind::relay), asker.src, m) : std::move(m), reliable);
}

// a message to pass on (it leaves as this node's: Transport::to), or one passed on to this node: true, inner the
// message it held, which the node takes as if its sender had sent it here, answered through the node that passed it
// on (message). A checkpoint's or a KV cache's pieces passed on go behind what else this node sends, as its own
// would (In flight, node_states.cpp): at once, a window of them would hold up this node's values.
bool Transport::relay_msg(Msg &m, Msg &inner)
{
	if (!set.relay)
		return false;
	const int dst = relay_header(m.h).to;
	if (dst != id) {
		const MsgKind k = relayed_kind(m);
		if (k == MsgKind::checkpoint || k == MsgKind::kv_cache) {
			up.add(BulkId{ m.h.request_id, ValueName{}, dst }, dst, std::move(m), true);
			pace();
			return false;
		}
		to(dst, std::move(m), false);
		return false;
	}
	return relay_unwrap(m, inner);
}

// A value to node x in pieces (those w wants, when given; one datagram when it fits), each as Transport::to
// sends a datagram; the bytes of data sent
size_t Transport::send_pieces(int x, const Msg &m, const PullItem *w, size_t *pieces)
{
	PieceRun r = PieceRun::of(m.h, m.data, (size_t)link.datagram_max);
	r.w = w;
	return send_run(x, r, pieces);
}

// A value's datagrams (r) to node x, as send_these sends them (from this node, saying whether it hears x), read in
// place; the bytes of data sent (and how many datagrams: pieces)
size_t Transport::send_run(int x, PieceRun r, size_t *pieces)
{
	const uint64_t now = clock.now();
	const bool heard = hears(x);
	if (layout.is_node(x))
		contacts.sent_to(x, now);
	r.h.src = id;
	set_heard(r.h, heard);
	size_t bytes = 0, n = 0;
	r.each([&](const MsgHeader &, const char *, size_t k) {
		up.sent(now, k);
		bytes += k;
		n++;
	});
	if (pieces)
		*pieces = n;
	net.pieces_to(x, r);
	return bytes;
}

size_t Transport::send_these(int x, std::vector<Msg> &&ps)
{
	const uint64_t now = clock.now();
	const bool heard = hears(x);
	if (layout.is_node(x))
		contacts.sent_to(x, now);
	size_t bytes = 0;
	for (Msg &p : ps) {
		p.h.src = id;
		set_heard(p.h, heard);
		up.sent(now, p.data.size());
		bytes += p.data.size();
	}
	net.datagrams_to(x, std::move(ps));
	return bytes;
}

// Pieces to node x through node r, which passes each on as it came, a datagram (Transport::to): each in a MsgKind::relay
// of its own, the piece and its header within an IP packet. A piece lost on the way is pulled by piece, as one sent
// straight is (Pull). The bytes of data sent.
size_t Transport::relay_pieces(int r, int x, const std::vector<Msg> &ps)
{
	const bool heard = hears(x);
	size_t bytes = 0;
	for (Msg p : ps) {
		p.h.src = id;
		set_heard(p.h, heard);
		bytes += p.data.size();
		to(r, relay_wrap(msg(MsgKind::relay), x, p), false);
	}
	return bytes;
}

// Values in pieces to several nodes one after another (what a stage hands on, the slices of a partial sum): the
// first piece to each of them first, saying (in_turn_flag, aux: 1 + milliseconds) when all of it to that node (the rest,
// and its parity) will have left this node's link up, then the rest to each in turn, then the parity to each it goes
// to with its parity (with_parity), of a value in pieces (one of one datagram has none).
// A node that waits for it knows it is in flight, behind what goes before it on this node's link,
// and does not take it for missing meanwhile: nothing else of this node's could tell it in time, as it would wait on the
// same link (Pull).
void Transport::send_in_turn(const std::vector<InTurn> &to)
{
	const uint64_t now = clock.now();
	const size_t max = std::max<size_t>((size_t)link.datagram_max, 1);
	std::vector<PieceRun> rs;
	rs.reserve(to.size());
	for (const InTurn &i : to)
		rs.push_back(PieceRun::of(*i.h, *i.data, max));
	// The parity to each it goes to with one, of a value in pieces: its bytes made once a value (the same pieces to
	// every node)
	auto with_parity = [&](size_t i) { return to[i].parity && rs[i].count() > 1; };
	std::vector<std::pair<const std::vector<char> *, std::vector<char>>> made;
	made.reserve(to.size());
	auto parity_run = [&](size_t i) {
		PieceRun p = rs[i];
		p.first = p.last = 0;
		p.with_parity = true;
		auto it = std::find_if(made.begin(), made.end(), [&](const auto &e) { return e.first == to[i].data; });
		if (it == made.end())
			it = made.emplace(made.end(), to[i].data, parity_bytes(*to[i].data, max));
		p.parity = &it->second;
		return p;
	};
	auto send_parities = [&] {
		for (size_t i = 0; i < to.size(); i++)
			if (with_parity(i))
				send_run(to[i].to, parity_run(i));
	};
	if (to.size() < 2) {
		for (size_t i = 0; i < to.size(); i++)
			send_run(to[i].to, rs[i]);
		send_parities();
		return;
	}
	// when all of it to each will have left this node's link up: its rest, then its parity after everyone's rest
	auto bytes_of = [&](size_t i, int k) {	// of datagram k of value i
		const size_t s = to[i].data->size();
		return rs[i].count() == 1 ? s : std::min(max, s - (size_t)k * max);
	};
	uint64_t t = std::max(up.free_at(), now);
	for (size_t i = 0; i < to.size(); i++)
		t += link.ns(bytes_of(i, 0));
	std::vector<uint64_t> until(to.size());
	for (size_t i = 0; i < to.size(); i++) {
		for (int k = 1; k < rs[i].count(); k++)
			t += link.ns(bytes_of(i, k));
		until[i] = t;
	}
	for (size_t i = 0; i < to.size(); i++)
		if (with_parity(i))
			until[i] = t += link.ns(max + 2);
	for (size_t i = 0; i < to.size(); i++) {
		PieceRun f = rs[i];
		f.last = 1;
		if (rs[i].count() > 1) {
			f.in_turn = true;
			f.in_turn_ms = (until[i] - now + 999999) / 1000000;
		}
		send_run(to[i].to, f);
	}
	for (size_t i = 0; i < to.size(); i++)
		if (rs[i].count() > 1) {
			PieceRun r = rs[i];
			r.first = 1;
			send_run(to[i].to, r);
		}
	send_parities();
}

// In flight: a checkpoint or a KV cache to node x (g), after everything that waits for this node's link up (a
// pushed copy, Where: behind all but the copies begun after it, Uplink::add): its pieces that w wants, or
// unasked (w none: a push, a KV cache given, the answer to a pull of the whole) its first ones, as many as a millisecond
// of this node's link takes (burst_pieces): x asks the rest at its own pace (BulkPulling::ask_pieces). Straight to x; each reliably
// through the node a pull came through (as any answer given at once goes: answer; the node passes them on in its own
// paced lane, relay_msg); an answer also through others when x is not heard directly, but not a pushed copy: no one asked for it. Of a message of header h and `data`, only the bytes of the pieces sent copied. A piece w
// wants that waits here still for x is not queued again (waiting: one did): x asked again only because nothing came
// for a while, and is told it is coming (pull_msg). Queued only: the caller paces them (pace) once it has queued all
// it sends. Returns the bytes of data sent.
size_t Transport::send_given(const BulkId &g, int through, const MsgHeader &h, const std::vector<char> &data, const PullItem *w,
				bool *waiting)
{
	const uint64_t now = clock.now();
	const int x = std::get<2>(g);
	PullItem left;
	w = up.begin(now, g, (int)pieces_in(data.size(), (size_t)link.datagram_max), w, left, waiting);
	size_t bytes = 0;
	auto add = [&](int dst, Msg &&a, size_t data, bool reliable, int piece) {
		bytes += data;
		up.add(g, dst, std::move(a), reliable, piece);
	};
	auto index = [](const Msg &p) { return p.h.part ? (int)(p.h.part & 0xffff) : -1; };
	PullItem first;
	if (!w) {
		first.name = std::get<1>(g);
		first.how = PullMode::these;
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
			add(r, relay_wrap(msg(MsgKind::relay), x, p), p.data.size(), true, index(p));
	};
	if (through >= 0 && through != x && set.relay)
		wrapped(through);
	else {
		if (!up.pushed(g) && relay_due_to(x))	// through one other node too, as a value is
			if (const int r = relay_for(x); r >= 0)
				wrapped(r);
		for (Msg &p : ps) {
			const int i = index(p);
			add(x, std::move(p), p.data.size(), false, i);
		}
	}
	return bytes;
}

// In flight: what waits for this node's link up goes once the link is free (Uplink::pace), each as this node sends it;
// it asks to be woken when the link is free again (NodeNetwork::wake_at), and goes on at its ticks too
void Transport::pace()
{
	const uint64_t now = clock.now();
	if (const uint64_t w = up.pace(now, [&](int x, Msg &&m) { to(x, std::move(m), true); },
				       [&](int x, std::vector<Msg> &&ps) { send_these(x, std::move(ps)); }))
		net.wake_at(w);
}

}	// namespace protocol
