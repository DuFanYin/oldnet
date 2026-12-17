// Getting there (transport.h). Every message leaves through to(): to one endpoint, saying whether this node hears it;
// a question also through third nodes when this node has not heard from the one it asks, or that one has not said it
// hears this node (relay.h), and an answer back the way its question came (answer); one passed on to another node
// through this one (relay_msg). A value larger than a datagram goes in pieces (pieces.h), to a node alone with its
// parity after them, to several in turn; a checkpoint's or a whole state's pieces wait for the link up and leave at
// its pace, behind everything else (on its way, node_states.cpp).
#include "protocol/node/transport.h"

#include <algorithm>

#include "protocol/pieces.h"
#include "protocol/relay.h"

using namespace base;

namespace protocol {

// ---- Contacts

const Contact &Contacts::of(int n) const
{
	static const Contact none;
	if (lay.is_node(n))
		return nodes[n];
	auto it = others_.find(n);
	return it != others_.end() ? it->second : none;
}

bool Contacts::hears(int n, uint64_t now) const
{
	if (lay.is_node(n))
		return nodes[n].hears(set, now);
	auto it = others_.find(n);
	return it != others_.end() && it->second.hears(set, now);
}

void Contacts::heard_from(const ReturnPath &from, bool heard_you, uint64_t now)
{
	if (lay.is_node(from.src))
		nodes[from.src].heard_from(now, from.straight(), heard_you, from.via);
	else
		others_[from.src].heard_from(now, from.straight(), heard_you, from.via);
}

void Contacts::sent_to(int n, uint64_t now)
{
	if (lay.is_node(n))
		nodes[n].sent_to(now);
	else if (auto it = others_.find(n); it != others_.end())
		it->second.sent_to(now);
}

bool Contacts::relay_due(int n, uint64_t now, uint64_t since)
{
	Contact &l = lay.is_node(n) ? nodes[n] : others_[n];
	return l.relay_due(set, now, since, l.there(set, now));
}

void Contacts::expire_others(uint64_t now)
{
	std::erase_if(others_, [&](const auto &e) { return now - e.second.heard > s_ns(set.expire_s); });
}

// ---- Transport

Msg Transport::msg(MsgKind k, uint32_t req, uint64_t attempt, uint16_t client_age) const
{
	Msg m = make_msg((uint16_t)k, req, 0, 0, 0);
	m.h.attempt = attempt;
	m.h.src = id;
	m.h.from = shard;
	m.h.age = client_age;
	return m;
}

// small messages go as datagrams (they may be lost: whoever needs something asks again), large ones
// reliably. Whatever leaves this node says it is from this node, one passed on too: the receiver
// answers a question through the node that passed it on (answer), and a runtime learns a
// client's address from the datagrams that say they are from it, and from what a node passes on from
// it, which carries the address (relayed_from; runtime/endpoint.cpp). It says too whether this node
// hears the receiver (the receiver's relay_due).
void Transport::to(int n, Msg &&m, bool reliable)
{
	const uint64_t now = clock.now();
	if (n == id || n < 0)
		return;
	m.h.src = id;
	m.h.flags = (uint16_t)((m.h.flags & ~HEARD) | (hears(n) ? HEARD : 0));
	contacts.sent_to(n, now);
	up.sent(now, m.data.size());
	// a K_RELAY of a datagram (a value's piece, to be passed on: relay_pieces) is one too, its header more
	const size_t most = (size_t)link.datagram_max + (m.h.type == K_RELAY ? sizeof(MsgHeader) : 0);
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
// node or a client: what this node has of a client is in client_contacts, and a client is on no shard
std::vector<int> Transport::relays(int n, int most)
{
	const uint64_t now = clock.now();
	auto contact = [this](int x) -> const Contact & { return contacts.of(x); };
	return relays_to(lay, set, id, n, now, most, contact, [this](int x) { return lay.is_node(x) ? directory[x].shard : -1; });
}

// does a question to endpoint n also go through others: Contact::relay_due, with what the directory has of a node,
// or what this node heard of a client (a client is there while heard from within Settings::gone_ms, as a
// node is)
bool Transport::relay_due_to(int n)
{
	const uint64_t now = clock.now();
	return contacts.relay_due(n, now, clock.started().value_or(now));
}

// a question to endpoint n, a node or a client; through others too when relay_due_to says so
void Transport::ask_to(int n, Msg &&m)
{
	if (n == id || n < 0)
		return;
	if (relay_due_to(n))
		for (int r : relays(n, set.relays))
			to(r, relay_wrap(msg(K_RELAY), n, m), false);
	to(n, std::move(m), false);
}

// An answer to a question goes the way the question came (asker.via: through the node that passed it on). One to a
// question that came directly also goes through others when relay_due says so, as a question would: across a
// one-way fault the asker's question comes directly, the answer does not go back directly, and a copy of the
// question that came through others may not be answered (what was sent for the first is on its way)
void Transport::answer(const ReturnPath &asker, Msg &&m, bool reliable)
{
	const int n = asker.src, through = asker.via;
	if (through < 0 || through == n || !set.relay) {
		if (set.direct_both_ways && relay_due_to(n))
			for (int r : relays(n, set.relays))
				to(r, relay_wrap(msg(K_RELAY), n, m), reliable);
		to(n, std::move(m), reliable);
		return;
	}
	to(through, relay_wrap(msg(K_RELAY), n, m), reliable);
}

// a message to pass on (it leaves as this node's: Transport::to), or one passed on to this node: true, inner the
// message it held, which the node takes as if its sender had sent it here, answered through the node that passed it
// on (message). A checkpoint's or a whole state's pieces passed on go behind what else this node sends, as its own
// would (On its way, node_states.cpp): at once, a window of them would hold up this node's values.
bool Transport::relay_msg(Msg &m, Msg &inner)
{
	if (!set.relay)
		return false;
	if (m.h.pos != id) {
		const uint16_t k = relayed_kind(m);
		if (k == K_CHECKPOINT || k == K_STATE) {
			const int dst = m.h.pos;
			up.add(BulkId{ m.h.req_id, ValueName{}, dst }, dst, std::move(m), true);
			pace();
			return false;
		}
		to(m.h.pos, std::move(m), false);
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
	const uint16_t heard = hears(x) ? HEARD : 0;
	if (lay.is_node(x))
		contacts.sent_to(x, now);
	r.h.src = id;
	r.h.flags = (uint16_t)((r.h.flags & ~HEARD) | heard);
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
	const uint16_t heard = hears(x) ? HEARD : 0;
	if (lay.is_node(x))
		contacts.sent_to(x, now);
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

// Pieces to node x through node r, which passes each on as it came, a datagram (Transport::to): each in a K_RELAY
// of its own, the piece and its header within an IP packet. A piece lost on the way is pulled by piece, as one sent
// straight is (Pull). The bytes of data sent.
size_t Transport::relay_pieces(int r, int x, const std::vector<Msg> &ps)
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
// to with its parity (parity_to), of a value in pieces (one of one datagram has none).
// A node that waits for it knows it is on its way, behind what goes before it on this node's link,
// and does not take it for lost meanwhile: nothing else of this node's could tell it in time, as it would wait on the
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

// On its way: a checkpoint or a whole state to node x (g), after everything that waits for this node's link up (a
// pushed copy, Take and keep: behind all but the copies begun after it, Uplink::add): its pieces that w wants, or
// unasked (w none: a push, a state given, the answer to a pull of the whole) its first ones, as many as a millisecond
// of this node's link takes (burst_pieces): x asks the rest at its own pace (BulkPulling::ask_pieces). Straight to x; each reliably
// through the node a pull came through (as any answer given at once goes: answer; the node passes them on in its own
// paced lane, relay_msg); an answer also through others when x is not heard directly (direct_both_ways), but not a pushed
// copy: no one asked for it. Of a message of header h and `data`, only the bytes of the pieces sent copied. A piece w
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
		if (!up.pushed(g) && set.direct_both_ways && relay_due_to(x))	// through one other node too, as a value is
			if (const int r = relay_for(x); r >= 0)
				wrapped(r);
		for (Msg &p : ps) {
			const int i = index(p);
			add(x, std::move(p), p.data.size(), false, i);
		}
	}
	return bytes;
}

// On its way: what waits for this node's link up goes once the link is free (Uplink::pace), each as this node sends it;
// it asks to be woken when the link is free again (NodeNetwork::wake_at), and goes on at its ticks too
void Transport::pace()
{
	const uint64_t now = clock.now();
	if (const uint64_t w = up.pace(now, [&](int x, Msg &&m) { to(x, std::move(m), true); },
				       [&](int x, std::vector<Msg> &&ps) { send_these(x, std::move(ps)); }))
		net.wake_at(w);
}

}	// namespace protocol
