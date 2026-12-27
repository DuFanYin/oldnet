// Tests of a requester (protocol/requester/requester.h) alone, fed the nodes' datagrams by hand: it names its request by
// what the nodes say and what it used; it counts the nodes that said they wrote it, so many and no fewer, and passes those
// that do not answer; a node that knows a greater number of its refuses it; with every token it says its next number until
// as many have written that; it leaves the ask for a token with a node, if it is to.
#include <algorithm>
#include <cstdint>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/bytes.h"
#include "protocol/base/formats.h"
#include "protocol/optimize/kept_asks.h"
#include "protocol/requester/requester.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Net : NodeNetwork {
	std::vector<std::pair<int, Datagram>> sent;
	std::vector<std::pair<int, Piece>> pieces;	// the pieces it gave, each alone in its datagram
	std::map<int, Stamp> last;	// the stamp of the last datagram sent to each
	uint32_t group = 0;
	void send(int to, std::vector<char> &&bytes) override
	{
		if (Piece p; decode_piece(bytes, group, p)) {
			pieces.emplace_back(to, std::move(p));
			return;
		}
		Datagram d;
		decode(bytes, group, d);
		last[to] = d.stamp;
		sent.emplace_back(to, d);
	}
	// the nodes it said r to since the last call, as wanted with so many tokens taken, or as ended (-1)
	std::set<int> told(const RequestSaid &r)
	{
		std::set<int> out;
		for (const auto &[to, d] : sent)
			if (std::find(d.requests.begin(), d.requests.end(), r) != d.requests.end())
				out.insert(to);
		sent.clear();
		return out;
	}
};

// two stages of two shards, eight nodes; a requester, endpoint 8, that counts on three of them; a prompt of one step, two
// tokens to make (steps 0 and 1)
struct OneRequester {
	const Layout layout = block_layout(2, 2, 8, 1);
	Net net;
	Requester q;
	uint64_t t = 1000000;
	static Settings counting(int nodes)
	{
		Settings s;
		s.nodes_said = nodes;
		return s;
	}
	explicit OneRequester(uint32_t used = 0) : q(layout, ModelShape(layout.G), counting(3), net, layout.N, { 1 }, 2)
	{
		net.group = q.group;
		q.start(t, used);
	}
	// node x answers what it was sent last: the number past those it knows of, and what it has written of the requester's;
	// and gives a piece, alone in its datagram
	void says(int x, uint32_t next, std::vector<RequestSaid> said = {}, std::optional<Piece> piece = {}, std::vector<Ask> asks = {})
	{
		Datagram d;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, t += 1000000 };
		d.echo = net.last[x];
		d.next = next;
		d.requests = std::move(said);
		d.asking = !asks.empty();
		d.asks = std::move(asks);
		q.message(t, x, encode(d, q.group));
		if (piece)
			q.message(t, x, encode_piece(*piece, x, q.group));
	}
	void wrote(int x, const RequestId &r) { says(x, r.number + 1, { RequestSaid{ r, 0 } }); }
};

}	// namespace

// Its number: past the greatest a node said it knows of, and past every one it used; none before a node says one. It
// speaks to one node until then, then to as many as it counts on, the first in its order (from its own place: node 0)
TEST(requester_names_its_request)
{
	for (const uint32_t used : { 0u, 4u, 9u }) {
		OneRequester o(used);
		CHECK(!o.q.request_id.number && o.net.sent.size() == 1 && o.net.sent[0].first == 0 && o.net.sent[0].second.requests.empty());
		o.net.sent.clear();
		o.says(0, 0);			// (it heard no other node yet: it says no number)
		CHECK(!o.q.request_id.number);
		o.says(0, 7);
		const RequestId r{ o.layout.N, std::max(7u, used + 1) };
		CHECK(o.q.request_id == r && o.q.used() == r.number);
		CHECK(o.net.told(RequestSaid{ r, 0 }) == (std::set<int>{ 0, 1, 2 }));
	}
}

// Accepted once as many nodes as it counts on said, each of itself, that it wrote the request: one that has its name alone
// counts for nothing, nor one that said so and then otherwise. One that does not answer is passed, and the next spoken to
TEST(requester_counts_who_wrote_it)
{
	OneRequester o;
	o.says(0, 5);
	const RequestId r = o.q.request_id;
	CHECK(r.number == 5 && o.net.told(RequestSaid{ r, 0 }) == (std::set<int>{ 0, 1, 2 }));
	o.wrote(0, r);
	o.says(1, 6, { RequestSaid{ r } });	// the name alone
	CHECK(!o.q.accepted());
	// node 2 answers nothing: once it is quiet it is passed, for node 3
	o.t += o.q.times.quiet_after(o.q.terms.link) + o.q.tick_ns();
	o.q.tick(o.t);
	const std::set<int> to = o.net.told(RequestSaid{ r, 0 });
	CHECK(to.count(3) && !to.count(0), "node 3 spoken to, node 0 not");
	o.wrote(1, r);
	CHECK(!o.q.accepted());
	o.says(1, 6, { RequestSaid{ { r.requester, 0 } } });	// it lost its storage
	o.wrote(3, r);
	CHECK(!o.q.accepted());
	o.wrote(1, r);
	CHECK(o.q.accepted() && !o.q.over() && !o.q.refused());
}

// A node knows a greater number of the requester's than the one it says: the request is taken as ended, refused
TEST(requester_refused)
{
	OneRequester o(3);
	o.says(0, 2);
	const RequestId r = o.q.request_id;
	CHECK(r.number == 4 && !o.q.refused());
	o.says(1, 9, { RequestSaid{ { r.requester, 8 } } });
	CHECK(o.q.refused() && !o.q.accepted());
}

// With every token it says the number after its request's, of which there is no request, to as many nodes, until they say
// they wrote that: then it has nothing more to say
TEST(requester_says_its_next_number)
{
	OneRequester o;
	o.says(0, 5);
	const RequestId r = o.q.request_id;
	for (int x : { 0, 1, 2 })
		o.wrote(x, r);
	const auto token = [&](int32_t step) {
		std::vector<char> b;
		put_int(b, 40 + step);
		return piece_at(token_name(r, step), b, 0);
	};
	o.says(0, 6, { RequestSaid{ r, 1 } }, token(0));
	CHECK(o.q.accepted() && !o.q.done() && o.q.tokens().out() == std::vector<int32_t>{ 40 });
	o.net.sent.clear();
	o.says(0, 6, { RequestSaid{ r, 2 } }, token(1));
	const RequestSaid next{ { r.requester, r.number + 1 } };
	CHECK(o.q.done() && o.q.used() == r.number + 1 && !o.q.over() && o.net.told(next).count(0));
	o.says(0, 7, { next });
	o.says(1, 7, { next });
	CHECK(!o.q.over());
	o.says(2, 7, { next });
	CHECK(o.q.over() && !o.q.refused());
}

// Asked for the request itself, or for a token it collected, it gives the value's piece alone in its datagram, which says
// nothing, and answers the ask with a datagram that says what it says. A token that comes of another requester's request,
// or of no node, is not its own
TEST(requester_gives_pieces_alone)
{
	OneRequester o;
	o.says(0, 5);
	const RequestId r = o.q.request_id;
	o.net.sent.clear();
	o.says(1, 6, { RequestSaid{ r } }, {}, { Ask{ request_name(r), 0, 0 } });
	Request back;
	CHECK(o.net.pieces.size() == 1 && o.net.pieces[0].first == 1 && o.net.pieces[0].second.name == request_name(r) &&
	      decode_request(o.net.pieces[0].second.bytes, back) && back.id == r);
	CHECK(std::count_if(o.net.sent.begin(), o.net.sent.end(), [](const auto &s) { return s.first == 1; }) == 1);
	for (int x : { 0, 1, 2 })
		o.wrote(x, r);
	const auto token = [&](const RequestId &of, int32_t step) {
		std::vector<char> b;
		put_int(b, 40 + step);
		return piece_at(token_name(of, step), b, 0);
	};
	o.q.message(o.t, 0, encode_piece(token({ r.requester + 1, r.number }, 0), 0, o.q.group));
	o.q.message(o.t, o.layout.N + 1, encode_piece(token(r, 0), o.layout.N + 1, o.q.group));
	CHECK(o.q.tokens().out().empty());
	o.q.message(o.t, 0, encode_piece(token(r, 0), 0, o.q.group));
	CHECK(o.q.tokens().out() == std::vector<int32_t>{ 40 });
	o.net.pieces.clear();
	o.says(1, 6, { RequestSaid{ r, 1 } }, {}, { Ask{ token_name(r, 0), 0, 0 } });
	CHECK(o.net.pieces.size() == 1 && o.net.pieces[0].second == token(r, 0));
}

// The ask for a token no node is said to have: with asks kept (makes_token), it is left with the one node that is to make
// it, whichever of the last stage's that is, as often as it is said: one that computes another request is not to make it,
// wherever that one stands. Else one after another is asked
TEST(requester_leaves_the_ask_for_a_token)
{
	for (const int32_t one : { -1, 2, 3, 6, 7 }) {	// (the last stage's nodes: this one alone computes the request, the others another; -1: not kept)
		OneRequester o;
		if (one >= 0)
			o.q.attach(makes_token);
		o.says(0, 5);
		const RequestId r = o.q.request_id;
		for (int x : { 0, 1, 2 })
			o.wrote(x, r);
		std::set<int> of;
		for (int k = 0; k < 40; k++) {
			for (int32_t x : { 2, 3, 6, 7 }) {
				Datagram d;
				d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t };
				d.echo = o.net.last[x];
				d.next = r.number + 1;
				d.self.shard = x % 4;
				d.self.loaded = true;
				d.section.request = x == (one < 0 ? 6 : one) ? r : RequestId{ r.requester, r.number + 7 };
				o.q.message(o.t, x, encode(d, o.q.group));
			}
			o.net.sent.clear();
			o.q.tick(o.t += o.q.times.ask_again(o.q.terms.link));
			for (const auto &[to, d] : o.net.sent)
				for (const Ask &a : d.asks)
					if (k >= 20 && a.name == token_name(r, 0))	// (all of them heard by then)
						of.insert(to);
		}
		CHECK(one >= 0 ? of == std::set<int>{ one } : of.size() >= 4, std::format("{}: asked of {}", one, of.size()));
	}
}
