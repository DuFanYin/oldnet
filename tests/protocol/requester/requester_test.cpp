// Tests of a requester (protocol/requester/requester.h) alone, fed the nodes' datagrams by hand: it names its request by
// what the nodes say and what it used; it counts the nodes that said they wrote it, so many and no fewer, and passes those
// that do not answer; a node that knows a greater number of its refuses it; with every token it says its next number until
// as many have written that.
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/bytes.h"
#include "protocol/requester/requester.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Net : NodeNetwork {
	std::vector<std::pair<int, Datagram>> sent;
	std::map<int, Stamp> last;	// the stamp of the last datagram sent to each
	uint32_t group = 0;
	void send(int to, std::vector<char> &&bytes) override
	{
		Datagram d;
		decode(bytes, group, d);
		last[to] = d.stamp;
		sent.emplace_back(to, d);
	}
	void log(const std::string &) override {}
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
	// node x answers what it was sent last: the number past those it knows of, and what it has written of the requester's
	void says(int x, uint32_t next, std::vector<RequestSaid> said = {}, std::optional<Piece> piece = {})
	{
		Datagram d;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, t += 1000000 };
		d.echo = net.last[x];
		d.next = next;
		d.requests = std::move(said);
		d.piece = std::move(piece);
		q.message(t, x, encode(d, q.group));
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
