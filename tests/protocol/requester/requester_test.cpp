// Tests of a Requester (protocol/requester/requester.h) alone, with the nodes' datagrams made by hand: how it takes its
// number, when its request is accepted, refused or finished, what it gives when asked, and which node it asks for a
// token.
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
#include "protocol/transport/pieces.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Net : NodeNetwork {
	std::vector<std::pair<int, Datagram>> sent;
	std::vector<std::pair<int, Piece>> pieces;  // the pieces it sent, each alone in its datagram
	std::map<int, Stamp> last_stamps;           // by endpoint: the stamp of the last datagram to it
	uint32_t group = 0;
	void send(int to, std::vector<char> &&bytes) override
	{
		if (std::optional<ReceivedPiece> received = decode_piece(bytes, group)) {
			pieces.emplace_back(to, std::move(received->piece));
			return;
		}
		const Datagram datagram = decode(bytes, group).value();
		last_stamps[to] = datagram.stamp;
		sent.emplace_back(to, datagram);
	}
	// The nodes that were sent this report since the last call.
	std::set<int> nodes_told(const RequestReport &report)
	{
		std::set<int> nodes;
		for (const auto &[to, datagram] : sent)
			if (std::find(datagram.request_reports.begin(), datagram.request_reports.end(), report) !=
				datagram.request_reports.end())
				nodes.insert(to);
		sent.clear();
		return nodes;
	}
};

// Two stages of two shards, eight nodes. The requester is endpoint 8 and needs three writers. Its prompt is one step,
// and two tokens are generated (steps 0 and 1).
struct OneRequester {
	const Layout layout = make_block_layout(2, 2, 8, 1);
	Net net;
	Requester requester;
	uint64_t now = 1000000;
	static Settings settings_with_writers(int nodes)
	{
		Settings settings;
		settings.required_writers = nodes;
		return settings;
	}
	explicit OneRequester(uint32_t used = 0)
		: requester(layout, ModelShape(layout.G), settings_with_writers(3), net, layout.N, { 1 }, 2)
	{
		net.group = requester.group_id;
		requester.start(now, used);
	}
	// The node answers what it was last sent: with one past the highest number it knows, its reports, and its asks.
	// A piece follows, alone in its datagram.
	void says(int node, uint32_t next, std::vector<RequestReport> reports = {}, std::optional<Piece> piece = {},
		std::vector<Ask> asks = {})
	{
		Datagram datagram;
		datagram.stamp = Stamp{ Incarnation{ 1, (uint32_t)node + 10 }, now += 1000000 };
		datagram.echo = net.last_stamps[node];
		datagram.lowest_free_request_number = next;
		datagram.request_reports = std::move(reports);
		datagram.wants_answer = !asks.empty();
		datagram.asks = std::move(asks);
		requester.receive_datagram(now, node, encode(datagram, requester.group_id));
		if (piece)
			requester.receive_datagram(now, node, encode_piece(*piece, node, requester.group_id));
	}
	void wrote(int node, const RequestId &request)
	{
		says(node, request.number + 1, { RequestReport{ request, 0 } });
	}
};

}  // namespace

// Its number is above the highest one a node knows, and above every one it used. Until a node reports one it has none,
// and speaks to one node. Then it speaks to as many as it needs, in its order: from its own place on, here node 0.
TEST(requester_takes_a_number_above_every_known_one)
{
	for (const uint32_t used : { 0u, 4u, 9u }) {
		OneRequester world(used);
		CHECK(!world.requester.request_id.number);
		CHECK(world.net.sent.size() == 1);
		CHECK(world.net.sent[0].first == 0);
		CHECK(world.net.sent[0].second.request_reports.empty());
		world.net.sent.clear();
		world.says(0, 0);  // it has heard no other node yet, so it reports no number
		CHECK(!world.requester.request_id.number);
		world.says(0, 7);
		const RequestId request{ world.layout.N, std::max(7u, used + 1) };
		CHECK(world.requester.request_id == request && world.requester.highest_used_number() == request.number);
		CHECK(world.net.nodes_told(RequestReport{ request, 0 }) == (std::set<int>{ 0, 1, 2 }));
	}
}

// Accepted once enough nodes have each said that they wrote the request. One that knows only its name does not count,
// nor one that said so and later said otherwise. One that does not answer is skipped, and the next is spoken to.
TEST(requester_is_accepted_once_enough_nodes_wrote_the_request)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id;
	CHECK(request.number == 5 && world.net.nodes_told(RequestReport{ request, 0 }) == (std::set<int>{ 0, 1, 2 }));
	world.wrote(0, request);
	world.says(1, 6, { RequestReport{ request } });  // the name alone
	CHECK(!world.requester.is_accepted());
	// Node 2 does not answer: once it is unresponsive it is skipped for node 3.
	world.now += world.requester.timing.unresponsive_after(world.requester.config.link) + world.requester.tick_ns();
	world.requester.tick(world.now);
	const std::set<int> to = world.net.nodes_told(RequestReport{ request, 0 });
	CHECK(to.count(3) && !to.count(0), "node 3 spoken to, node 0 not");
	world.wrote(1, request);
	CHECK(!world.requester.is_accepted());
	world.says(1, 6, { RequestReport{ { request.requester, 0 } } });  // it lost its storage
	world.wrote(3, request);
	CHECK(!world.requester.is_accepted());
	world.wrote(1, request);
	CHECK(world.requester.is_accepted() && !world.requester.is_finished() && !world.requester.is_superseded());
}

// A node knows a higher number of this requester than the one it says: the request has ended, and is refused.
TEST(requester_is_refused_if_a_node_knows_a_higher_number)
{
	OneRequester world(3);
	world.says(0, 2);
	const RequestId request = world.requester.request_id;
	CHECK(request.number == 4 && !world.requester.is_superseded());
	world.says(1, 9, { RequestReport{ { request.requester, 8 } } });
	CHECK(world.requester.is_superseded() && !world.requester.is_accepted());
}

// With every token it says the number after its request's, which names no request, until enough nodes say they wrote
// that. Then it is finished.
TEST(requester_announces_its_next_number_once_it_has_all_tokens)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id;
	for (int node : { 0, 1, 2 })
		world.wrote(node, request);
	const auto token = [&](int32_t step) {
		std::vector<char> bytes;
		append_int(bytes, 40 + step);
		return make_piece(token_name(request, step), bytes, 0);
	};
	world.says(0, 6, { RequestReport{ request, 1 } }, token(0));
	CHECK(world.requester.is_accepted() && !world.requester.has_all_tokens() &&
		world.requester.tokens().tokens == std::vector<int32_t>{ 40 });
	world.net.sent.clear();
	world.says(0, 6, { RequestReport{ request, 2 } }, token(1));
	const RequestReport next{ { request.requester, request.number + 1 } };
	CHECK(world.requester.has_all_tokens());
	CHECK(world.requester.highest_used_number() == request.number + 1);
	CHECK(!world.requester.is_finished());
	CHECK(world.net.nodes_told(next).count(0));
	world.says(0, 7, { next });
	world.says(1, 7, { next });
	CHECK(!world.requester.is_finished());
	world.says(2, 7, { next });
	CHECK(world.requester.is_finished() && !world.requester.is_superseded());
}

// Asked for the request, or for a token it collected, it sends the value's piece alone in its datagram, and answers the
// ask with another. It ignores a token of another requester's request, and one that no node sent.
TEST(requester_sends_a_piece_alone_in_its_datagram)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id;
	world.net.sent.clear();
	world.says(1, 6, { RequestReport{ request } }, {}, { Ask{ request_name(request), 0, 0 } });
	CHECK(world.net.pieces.size() == 1);
	CHECK(world.net.pieces[0].first == 1);
	CHECK(world.net.pieces[0].second.name == request_name(request));
	CHECK(decode_request(world.net.pieces[0].second.bytes).value().id == request);
	CHECK(std::count_if(world.net.sent.begin(), world.net.sent.end(),
		      [](const auto &sent) { return sent.first == 1; }) == 1);
	for (int node : { 0, 1, 2 })
		world.wrote(node, request);
	const auto token = [&](const RequestId &of_request, int32_t step) {
		std::vector<char> bytes;
		append_int(bytes, 40 + step);
		return make_piece(token_name(of_request, step), bytes, 0);
	};
	world.requester.receive_datagram(world.now, 0,
		encode_piece(token({ request.requester + 1, request.number }, 0), 0, world.requester.group_id));
	world.requester.receive_datagram(world.now, world.layout.N + 1,
		encode_piece(token(request, 0), world.layout.N + 1, world.requester.group_id));
	CHECK(world.requester.tokens().tokens.empty());
	world.requester.receive_datagram(world.now, 0, encode_piece(token(request, 0), 0, world.requester.group_id));
	CHECK(world.requester.tokens().tokens == std::vector<int32_t>{ 40 });
	world.net.pieces.clear();
	world.says(1, 6, { RequestReport{ request, 1 } }, {}, { Ask{ token_name(request, 0), 0, 0 } });
	CHECK(world.net.pieces.size() == 1 && world.net.pieces[0].second == token(request, 0));
}

// What happens at one time may change what the requester says. Here node 0 asks it, and both tokens come, with no word
// of node 0's in between, so all it is sent carries one echo. The node must take each datagram as later than the one
// before, and know at the end that the requester has both tokens.
TEST(requester_stamps_every_datagram_later_than_the_last)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id;
	for (int node : { 0, 1, 2 })
		world.wrote(node, request);
	world.net.sent.clear();
	world.says(0, 6, { RequestReport{ request, 0 } }, {}, { Ask{ request_name(request), 0, 0 } });
	for (int32_t step : { 0, 1 }) {
		std::vector<char> bytes;
		append_int(bytes, 40 + step);
		world.requester.receive_datagram(world.now, 0,
			encode_piece(make_piece(token_name(request, step), bytes, 0), 0, world.requester.group_id));
	}
	CHECK(world.requester.has_all_tokens());
	PeerRecords records_of_node(world.requester.timing, world.requester.config.link, world.layout.N);
	int heard = 0;
	for (const auto &[to, datagram] : world.net.sent)
		if (to == 0) {
			CHECK(records_of_node.record_datagram(datagram, world.now).is_newer);
			heard++;
		}
	CHECK(heard >= 2);
	CHECK(records_of_node.records_by_node.at(world.layout.N).lane.record.first_missing_token_step == 2);
}

// It asks for the next token alone, though a node says it holds the one after it too, and asks for that one as soon as
// the next has come. A token it did not ask for yet it does not take.
TEST(requester_asks_for_one_token_at_a_time)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id;
	for (int node : { 0, 1, 2 })
		world.wrote(node, request);
	const auto token = [&](int32_t step) {
		std::vector<char> bytes;
		append_int(bytes, 40 + step);
		return encode_piece(make_piece(token_name(request, step), bytes, 0), 0, world.requester.group_id);
	};
	const auto asked_steps = [&] {
		std::vector<int32_t> steps;
		for (const auto &[to, datagram] : world.net.sent)
			for (const Ask &ask : datagram.asks)
				steps.push_back(ask.name.step);
		world.net.sent.clear();
		return steps;
	};
	world.says(0, 6, { RequestReport{ request, 2 } });
	asked_steps();
	const uint64_t retry_interval = world.requester.timing.retry_interval(world.requester.config.link);
	for (int ask = 0; ask < 3; ask++) {
		world.requester.tick(world.now += retry_interval);
		CHECK(asked_steps() == std::vector<int32_t>{ 0 });
		world.requester.tick(world.now += retry_interval / 2);
		CHECK(asked_steps().empty());
		world.now += retry_interval / 2;
	}
	world.requester.receive_datagram(world.now, 0, token(1));
	CHECK(world.requester.tokens().tokens.empty());
	asked_steps();
	world.requester.receive_datagram(world.now, 0, token(0));
	CHECK(world.requester.tokens().tokens == std::vector<int32_t>{ 40 });
	CHECK(asked_steps() == std::vector<int32_t>{ 1 });
	world.requester.receive_datagram(world.now, 0, token(1));
	CHECK(world.requester.has_all_tokens());
}

// With kept asks (will_produce_token), the ask for a token that no node is said to hold goes every time to the one node
// that will make it, whichever of the last stage's nodes that is. A node that computes another request will not make
// it. Without kept asks the candidates are asked one after another.
TEST(requester_asks_the_producer_for_a_token_nobody_holds)
{
	// the one node of the last stage that computes the request; -1: no kept asks, and it is node 6
	for (const int32_t computing_node : { -1, 2, 3, 6, 7 }) {
		OneRequester world;
		if (computing_node >= 0)
			world.requester.set_producer_forecast(will_produce_token);
		world.says(0, 5);
		const RequestId request = world.requester.request_id;
		for (int node : { 0, 1, 2 })
			world.wrote(node, request);
		std::set<int> asked_nodes;
		for (int round = 0; round < 40; round++) {
			for (int32_t node : { 2, 3, 6, 7 }) {
				Datagram datagram;
				datagram.stamp = Stamp{ Incarnation{ 1, (uint32_t)node + 10 }, world.now };
				datagram.echo = world.net.last_stamps[node];
				datagram.lowest_free_request_number = request.number + 1;
				datagram.node_record.shard = node % 4;
				datagram.node_record.is_loaded = true;
				datagram.lane.request = node == (computing_node < 0 ? 6 : computing_node)
					? request
					: RequestId{ request.requester, request.number + 7 };
				world.requester.receive_datagram(
					world.now, node, encode(datagram, world.requester.group_id));
			}
			world.net.sent.clear();
			world.requester.tick(
				world.now += world.requester.timing.retry_interval(world.requester.config.link));
			for (const auto &[to, datagram] : world.net.sent)
				for (const Ask &ask : datagram.asks)
					// all of them were heard by then
					if (round >= 20 && ask.name == token_name(request, 0))
						asked_nodes.insert(to);
		}
		CHECK(computing_node >= 0 ? asked_nodes == std::set<int>{ computing_node } : asked_nodes.size() >= 4,
			std::format("{}: asked of {}", computing_node, asked_nodes.size()));
	}
}
