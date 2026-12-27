// What a node hears and says: each field of an arriving datagram goes to the unit that keeps what it tells of; every
// datagram it sends begins with the same header, gets its stamp and goes to the network here; and which requests it
// speaks of to an endpoint, in the room there is for three.
#include <algorithm>
#include <format>

#include "protocol/node/node.h"

namespace protocol {

// ---- what it hears

void Node::message(int from, std::vector<char> &&bytes)
{
	// A piece of a value, alone in its datagram, from a node or a requester (the request itself, a token). It tells
	// nothing of its sender, which does not count as heard by it; the node settles for it only when Asker::take
	// says so.
	if (Piece p; decode_piece(bytes, group, p)) {
		if (from == id || !(layout.is_node(from) || layout.is_requester(from)) || !env.graph.of_layout(p.name))
			return;
		counts_.datagrams_in++;
		counts_.pieces_in++;
		// a piece has no stamp: the life its sender was last heard in
		const Asker::Took took = asker_.take(p, from, peers.ev.life_heard(from), now);
		counts_.pieces_unused += !took.taken;
		if (took.settles)
			settle();
		return;
	}
	Datagram d;
	if (!decode(bytes, group, d))
		return;
	// No node of the group says a name that is none of the layout's values, nor a shard that is none of the
	// layout's: such a datagram is dropped. (So what is kept of each node, a roster entry with a bit per shard, is
	// no more than the layout's shards take: Roster::held_most)
	if (!of_layout(layout, env.graph, d))
		return;
	d.from = from;
	counts_.datagrams_in++;
	// an echo of another process's stamp, of its incarnation or a later one: its storage was wiped (it gave the
	// incarnation again), and the others heard a process before it; it takes the incarnation after, which its
	// storage keeps for its next start
	if (peers.wiped(d))
		store.incarnation_put(peers.ev.life.incarnation);
	peers.ev.own_echo(d);
	const bool back = hear(std::move(d));
	settle();
	// its roster and this one's differ, and no datagram went to it for what it sent: one goes, with this one's
	// digest and the entries it lacks (Roster::heard)
	if (back && peers.roster.due(from))
		send(from, head(from, datagram_bytes));
}

bool Node::hear(Datagram &&d)
{
	const bool node = layout.is_node(d.from);
	if (d.from == id || (!node && !layout.is_requester(d.from)))
		return false;
	// (a requester speaks of its own requests alone)
	if (!node)
		std::erase_if(d.requests, [&](const RequestSaid &s) { return s.request.requester != d.from; });
	if (node)
		told_.heard_node();
	// What it says of itself and of its lane, and what it tells of the roster, is taken before what it says of the
	// requests: whether its word of those counts goes by whether it is there, with this very datagram heard.
	const auto computes = [&] {
		const Evidence &ev = std::as_const(peers).ev;
		const auto e = ev.seen.find(d.from);
		return node && e != ev.seen.end() ? e->second.said.request : RequestId{};
	};
	const RequestId computed = computes();
	bool back = false;
	peers.hear(d, now, back);
	// it computes another request now: the asks it left here for the former one's steps are dropped
	if (computed && computes() != computed)
		giver_.let_go(d.from, computed);
	headers.hear(d.from, d.requests, d.next, [this](int32_t x) { return is_there(x); });
	choose();
	for (const RequestSaid &s : d.requests)
		asker_.heard(d.from, s);
	// another keeps an entry of this node of a life not earlier than its own: its storage was wiped, as by such an
	// echo (message)
	if (peers.wiped_by_an_entry())
		store.incarnation_put(peers.ev.life.incarnation);
	// what it says of the values this node asked it for, and of the asks this node said were as before
	asker_.answered(d);
	if (d.asking || !d.asks.empty())
		answer(d);
	if (node && peers.met_answers(d))
		tell_ago(d.from);
	// the word it waits for to leave its shard is this one, of a lower node that says, since it was matched, that it
	// is on the shard: it is judged now, not at its next meeting period (and at no other datagram: the matching
	// looks at every node)
	if (node && matched.to >= 0 && d.from < id)
		if (const Entry *e = peers.ev.answered(d.from, matched.since); e && e->self.shard == res.shard())
			fill_vacancy();
	return back;
}

// ---- what it says

// The header every datagram to endpoint `to` begins with: who the node is, as it last said of itself; its echo of that
// endpoint; the request its lane computes and its record; what it says of the requests (speak_of); its roster's digest,
// with as many of the entries that endpoint is to be told (Roster::tell) as keep the header within `most` bytes. It
// knows nothing of what a datagram asks or answers: who sends one adds that.
Datagram Node::head(int32_t to, size_t most)
{
	Datagram d;
	d.from = id;
	d.echo = peers.ev.echo_for(to);
	d.self = self_;
	d.section = Section{ lane_.request(), lane_.record() };
	speak_of(to, d);
	d.roster = peers.roster.digest();
	const size_t size = header_size(d);
	d.entries = peers.tell(to, most > size ? most - size : 0, now);
	return d;
}

// The words of a datagram that the core says never: that the asks left are as before, and the answer to that; that what
// is asked was lost on its way; that an ask is kept; an ask for what is ready alone, of a value that takes no slot (one
// that does, the core asks so).
uint64_t Node::optimization_words(const Datagram &d) const
{
	uint64_t words = d.as_before.has_value() + d.as_before_answer.has_value();
	for (const Ask &a : d.asks)
		words += a.lost + (a.ready && !asker_.asked_takes_slot(a.name));
	for (const Answer &s : d.answers)
		words += s.kept;
	return words;
}

// Sends a datagram: it gets the node's stamp, and what it asks and tells of the roster is recorded (Peers::sent).
// Returns the stamp it went with.
uint64_t Node::send(int32_t to, Datagram &&d)
{
	const uint64_t stamp = peers.sent(to, d, now);
	// (of the words of the optimizations, those that a piece is taken as lost are of either; the others of the asks kept)
	const uint64_t words = optimization_words(d);
	counts_.optimization_words += words;
	counts_.kept_ask_words += words - (uint64_t)std::count_if(d.asks.begin(), d.asks.end(), [](const Ask &a) { return a.lost; });
	std::vector<char> b = encode(d, group);
	counts_.datagrams_out++;
	counts_.bytes_out += b.size();
	up.sent(b.size(), now);
	net.send(to, std::move(b));
	return stamp;
}

// a piece of a value goes alone in its datagram, with no stamp
void Node::send_piece(int32_t to, const Piece &piece)
{
	std::vector<char> b = encode_piece(piece, id, group);
	counts_.optimization_words += piece.parity != 0;	// (a parity is one too)
	counts_.parity_words += piece.parity != 0;
	counts_.datagrams_out++;
	counts_.bytes_out += b.size();
	up.sent(b.size(), now);
	net.send(to, std::move(b));
}

Self Node::make_self() const
{
	Self s;
	s.shard = res.shard();
	s.loaded = shard_loaded();
	s.storage = peers.roster.mine().storage;
	return s;
}

// The requests it speaks of to x (Told::says), by what x said of the requests as this node heard it: the request it
// computes, and the one it spoke of in its turn last
void Node::speak_of(int32_t to, Datagram &d)
{
	const Evidence &ev = std::as_const(peers).ev;
	const auto of = layout.is_node(to) ? ev.seen.find(to) : ev.seen.end();
	Told::Says s = told_.says(to, of != ev.seen.end() ? std::optional(Told::Theirs{ of->second.said.request.requester, of->second.turn }) : std::nullopt, lane_.request().requester, headers);
	d.requests = std::move(s.requests);
	d.next = s.next;
}

// Its entry in the roster: where it is, what its storage holds, and the shards it is to be asked for what is made there
// though it is on them no more, by its logs (shards_logged): an entry says no more than a few of them, the first
// (Listing::left). It is as it was while what it follows from is (Listed)
void Node::list_itself()
{
	const Listed by{ peers.ev.life, res.shard(), res.stored_changes(), logs.changes() };
	const bool same = listed_.is(by);
	if (same && !verifier_.on())
		return;
	const bool other = peers.list_own(res.shard(), res.said(), shards_logged(layout, id, res.shard(), logs));
	verifier_.check([&] { return !(other && same); }, "its entry in the roster was to be other");
	listed_.set(by);
}

void Node::ask_about_itself(int32_t x)
{
	// (a requester's address comes with what it sends)
	if (x == id || (!layout.is_node(x) && !peers.ev.heard_of(x)))
		return;
	Datagram d = head(x, datagram_bytes);
	d.asking = true;
	send(x, std::move(d));
}

// The next node of its turn through all the others is met (Peers::meet): the two rosters are made the same by what goes
// between them, and each is told how long ago the other knew each node alive
void Node::meet(bool period)
{
	if (const int32_t x = peers.meet(now, period); x >= 0) {
		Datagram d = head(x, datagram_bytes);
		d.asking = d.meeting = true;
		peers.met_by(send(x, std::move(d)));
	}
}

void Node::tell_ago(int32_t x)
{
	for (size_t from = 0; from < (size_t)layout.N; from += ago_most) {
		Datagram d = head(x, header_most);
		d.ago_from = (uint16_t)from;
		d.ago = peers.hearsay.ago((int32_t)from, id, now);
		send(x, std::move(d));
	}
}

// ---- what it asks of others (protocol/exchange/asking.h), said

// What it asks goes in datagrams (say_in_datagrams), each begun with what it says of itself to that endpoint.
void Node::say(Asks &&asks)
{
	say_in_datagrams(
		std::move(asks), [&](int32_t to) { return head(to, header_most); },
		[&](int32_t to, Datagram &&d) { send(to, std::move(d)); });
}

// ---- what others ask of it (protocol/exchange/giving.h), answered

// The asks of a datagram are answered by the giving side (Giver::answer); the asker is told at once that it was heard
// (what it is given waits for the uplink), and of each value it asked for, how it is here (Answer): held, behind so
// much; being read; not held. Of the asks it left here and said to be as before (AsBefore): that they are, or that none
// is, and then the asker says them one by one.
void Node::answer(const Datagram &d)
{
	Giver::Said given = giver_.answer(d, self_, now);
	if (d.meeting && layout.is_node(d.from))
		tell_ago(d.from);
	else if (d.asking) {
		// (fewer than the bytes the asks took)
		Datagram back = head(d.from, datagram_bytes - answers_size(given.answers.size(), given.as_before.has_value()));
		put_answers(back, std::move(given.answers), given.as_before);	// (what it says of itself may be larger than that)
		send(d.from, std::move(back));
	}
}

// who waited for what a holding makes no more is told so, by what the node says of itself: its record says what it
// holds instead
void Node::tell_no_more(const std::set<int32_t> &askers)
{
	for (int32_t x : askers)
		send(x, head(x, datagram_bytes));
}

// What waits for its uplink leaves (Uplink::drain), except what is for a node that is gone, or for a requester that is
// absent. Each piece goes alone in its datagram (encode_piece).
void Node::drain()
{
	up.drain(
		now, [&](int32_t to) { return peers.gone(to, now); },
		[&](int32_t to, const Piece &piece) { send_piece(to, piece); });
	// what left makes room for what is next to be read for others
	holdings_.read(now);
}

}	// namespace protocol
