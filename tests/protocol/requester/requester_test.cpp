// Tests of a Requester alone, with the nodes' datagrams made by hand.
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
#include "tests/protocol/times.h"

using namespace protocol;

namespace {

struct NotedNetwork : NodeNetwork {
	std::vector<std::pair<int, Datagram>> sent;
	std::vector<std::pair<int, Piece>> pieces;  // the pieces it sent, each alone in its datagram
	std::map<int, Stamp> last_stamps;           // by endpoint: the stamp of the last datagram to it
	uint32_t group_id = 0;
	void send(int32_t to, std::vector<char> &&bytes) override
	{
		if (std::optional<ReceivedPiece> received = decode_piece(bytes, group_id)) {
			pieces.emplace_back(to, std::move(received->piece));
			return;
		}
		const Datagram datagram = decode(bytes, group_id).value();
		last_stamps[to] = datagram.stamp;
		sent.emplace_back(to, datagram);
	}
	// The nodes that were sent this report since the last call.
	std::set<int32_t> nodes_told(const RequestReport &report)
	{
		std::set<int32_t> nodes;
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
	NotedNetwork network;
	Requester requester;
	uint64_t now = 1000000;
	static Settings settings_with_writers(int nodes)
	{
		Settings settings;
		settings.required_writers = nodes;
		return settings;
	}
	explicit OneRequester(uint32_t used = 0)
		: requester(layout, ModelShape(layout.G), settings_with_writers(3), network, layout.N, { 1 }, 2)
	{
		network.group_id = requester.group_id();
		requester.start(at(now), used);
	}
	// The node answers what it was last sent: with one past the highest number it knows, its reports, and its asks.
	// A piece follows, alone in its datagram.
	void says(int32_t node, uint32_t lowest_free_number, std::vector<RequestReport> reports = {},
		std::optional<Piece> piece = {}, std::vector<Ask> asks = {})
	{
		Datagram datagram;
		datagram.stamp = Stamp{ Incarnation{ 1, static_cast<uint32_t>(node) + 10 }, at(now += 1000000) };
		datagram.echo = network.last_stamps[node];
		datagram.lowest_free_request_number = lowest_free_number;
		datagram.request_reports = std::move(reports);
		datagram.wants_answer = !asks.empty();
		datagram.asks = std::move(asks);
		requester.receive_datagram(at(now), node, encode(datagram, requester.group_id()));
		if (piece)
			requester.receive_datagram(at(now), node, encode_piece(*piece, node, requester.group_id()));
	}
	void wrote(int32_t node, const RequestId &request)
	{
		says(node, request.number + 1, { RequestReport{ request, 0 } });
	}
};

}  // namespace

// Until a node reports a number it has none, and speaks to one node. Then it speaks to as many as it needs, from its
// own place on: here from node 0.
TEST(requester_takes_a_number_above_every_known_one)
{
	for (const uint32_t used : { 0u, 4u, 9u }) {
		OneRequester world(used);
		CHECK(!world.requester.request_id().number);
		CHECK(world.network.sent.size() == 1);
		CHECK(world.network.sent[0].first == 0);
		CHECK(world.network.sent[0].second.request_reports.empty());
		world.network.sent.clear();
		world.says(0, 0);  // it has heard no other node yet, so it reports no number
		CHECK(!world.requester.request_id().number);
		world.says(0, 7);
		const RequestId request{ world.layout.N, std::max(7u, used + 1) };
		CHECK(world.requester.request_id() == request &&
			world.requester.highest_used_number() == request.number);
		CHECK(world.network.nodes_told(RequestReport{ request, 0 }) == (std::set<int32_t>{ 0, 1, 2 }));
	}
}

// A node that knows only the request's name does not count, nor one that said it wrote it and later said otherwise. One
// that does not answer is skipped, and the next is spoken to.
TEST(requester_is_accepted_once_enough_nodes_wrote_the_request)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id();
	CHECK(request.number == 5 &&
		world.network.nodes_told(RequestReport{ request, 0 }) == (std::set<int32_t>{ 0, 1, 2 }));
	world.wrote(0, request);
	world.says(1, 6, { RequestReport{ request } });  // the name alone
	CHECK(!world.requester.is_accepted());
	// Node 2 does not answer: once it is unresponsive it is skipped for node 3.
	world.now += (world.requester.timing().unresponsive_after(world.requester.config().link) +
		world.requester.tick_interval())
			     .ns();
	world.requester.tick(at(world.now));
	const std::set<int32_t> to = world.network.nodes_told(RequestReport{ request, 0 });
	CHECK(to.count(3) && !to.count(0), "node 3 spoken to, node 0 not");
	world.wrote(1, request);
	CHECK(!world.requester.is_accepted());
	world.says(1, 6, { RequestReport{ { request.requester, 0 } } });  // it lost its storage
	world.wrote(3, request);
	CHECK(!world.requester.is_accepted());
	world.wrote(1, request);
	CHECK(world.requester.is_accepted() && !world.requester.is_finished() && !world.requester.is_superseded());
}

// Datagrams may come in another order than they were said in. Node 2 said that it knows the request's name, and after
// that, that it wrote the request: the later word stands though the earlier one comes last.
TEST(requester_keeps_the_later_word_of_a_node_whichever_comes_last)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id();
	world.wrote(0, request);
	world.wrote(1, request);
	const auto comes = [&](uint64_t said_at, RequestReport report) {
		Datagram datagram;
		datagram.stamp = Stamp{ Incarnation{ 1, 12 }, at(said_at) };
		datagram.echo = world.network.last_stamps[2];
		datagram.lowest_free_request_number = request.number + 1;
		datagram.request_reports = { report };
		world.requester.receive_datagram(
			at(world.now += 1000000), 2, encode(datagram, world.requester.group_id()));
	};
	const uint64_t said_first = world.now + 1, said_later = world.now + 2;
	comes(said_later, RequestReport{ request, 0 });
	CHECK(world.requester.is_accepted());
	comes(said_first, RequestReport{ request });
	CHECK(world.requester.is_accepted());
}

// Before it has a number the requester speaks to one node. Nodes that do not answer are not waited for one by one: for
// each that was told a retry interval ago and is not heard, two more are told, so those told double with each interval.
TEST(requester_tells_twice_as_many_nodes_while_none_answers)
{
	OneRequester world;
	CHECK(world.network.sent.size() == 1 && world.network.sent[0].first == 0);
	world.network.sent.clear();
	const Duration retry_interval = world.requester.timing().retry_interval(world.requester.config().link);
	const auto told_a_retry_interval_later = [&] {
		world.now += retry_interval.ns();
		world.requester.tick(at(world.now));
		std::set<int32_t> nodes;
		for (const auto &[to, datagram] : world.network.sent)
			nodes.insert(to);
		world.network.sent.clear();
		return nodes;
	};
	const auto str = [](const std::set<int32_t> &nodes) {
		std::string text;
		for (int32_t node : nodes)
			text += std::format(" {}", node);
		return text;
	};
	const std::set<int32_t> second = told_a_retry_interval_later(), third = told_a_retry_interval_later();
	// node 0 is told again too: its retry is due
	CHECK(second == (std::set<int32_t>{ 0, 1, 2 }), str(second));
	CHECK(third == (std::set<int32_t>{ 3, 4, 5, 6 }), str(third));
}

TEST(requester_is_refused_if_a_node_knows_a_higher_number)
{
	OneRequester world(3);
	world.says(0, 2);
	const RequestId request = world.requester.request_id();
	CHECK(request.number == 4 && !world.requester.is_superseded());
	world.says(1, 9, { RequestReport{ { request.requester, 8 } } });
	CHECK(world.requester.is_superseded() && !world.requester.is_accepted());
}

TEST(requester_announces_its_next_number_once_it_has_all_tokens)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id();
	for (int32_t node : { 0, 1, 2 })
		world.wrote(node, request);
	const auto token = [&](int32_t step) {
		std::vector<char> bytes;
		append_int(bytes, 40 + step);
		return make_piece(token_name(request, step), bytes, 0);
	};
	world.says(0, 6, { RequestReport{ request, 1 } }, token(0));
	CHECK(world.requester.is_accepted() && !world.requester.has_all_tokens() &&
		world.requester.tokens().tokens.entries() == std::vector<int32_t>{ 40 });
	world.network.sent.clear();
	world.says(0, 6, { RequestReport{ request, 2 } }, token(1));
	const RequestReport next{ { request.requester, request.number + 1 } };
	CHECK(world.requester.has_all_tokens());
	CHECK(world.requester.highest_used_number() == request.number + 1);
	CHECK(!world.requester.is_finished());
	CHECK(world.network.nodes_told(next).count(0));
	world.says(0, 7, { next });
	world.says(1, 7, { next });
	CHECK(!world.requester.is_finished());
	world.says(2, 7, { next });
	CHECK(world.requester.is_finished() && !world.requester.is_superseded());
}

// It answers the ask with a datagram besides the piece. It ignores a token of another requester's request, and one that
// no node sent.
TEST(requester_sends_a_piece_alone_in_its_datagram)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id();
	world.network.sent.clear();
	world.says(1, 6, { RequestReport{ request } }, {}, { Ask{ request_name(request), 0, 0 } });
	CHECK(world.network.pieces.size() == 1);
	CHECK(world.network.pieces[0].first == 1);
	CHECK(world.network.pieces[0].second.name == request_name(request));
	CHECK(decode_request(world.network.pieces[0].second.bytes).value().id == request);
	CHECK(std::count_if(world.network.sent.begin(), world.network.sent.end(),
		      [](const auto &sent) { return sent.first == 1; }) == 1);
	for (int32_t node : { 0, 1, 2 })
		world.wrote(node, request);
	const auto token = [&](const RequestId &of_request, int32_t step) {
		std::vector<char> bytes;
		append_int(bytes, 40 + step);
		return make_piece(token_name(of_request, step), bytes, 0);
	};
	world.requester.receive_datagram(at(world.now), 0,
		encode_piece(token({ request.requester + 1, request.number }, 0), 0, world.requester.group_id()));
	world.requester.receive_datagram(at(world.now), world.layout.N + 1,
		encode_piece(token(request, 0), world.layout.N + 1, world.requester.group_id()));
	CHECK(world.requester.tokens().tokens.empty());
	world.requester.receive_datagram(
		at(world.now), 0, encode_piece(token(request, 0), 0, world.requester.group_id()));
	CHECK(world.requester.tokens().tokens.entries() == std::vector<int32_t>{ 40 });
	world.network.pieces.clear();
	world.says(1, 6, { RequestReport{ request, 1 } }, {}, { Ask{ token_name(request, 0), 0, 0 } });
	CHECK(world.network.pieces.size() == 1 && world.network.pieces[0].second == token(request, 0));
}

// Node 0 asks it and both tokens come at one time, with no word of node 0's in between, so all it is sent carries one
// echo. The node must take each datagram as later than the one before.
TEST(requester_stamps_every_datagram_later_than_the_last)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id();
	for (int32_t node : { 0, 1, 2 })
		world.wrote(node, request);
	world.network.sent.clear();
	world.says(0, 6, { RequestReport{ request, 0 } }, {}, { Ask{ request_name(request), 0, 0 } });
	for (int32_t step : { 0, 1 }) {
		std::vector<char> bytes;
		append_int(bytes, 40 + step);
		world.requester.receive_datagram(at(world.now), 0,
			encode_piece(make_piece(token_name(request, step), bytes, 0), 0, world.requester.group_id()));
	}
	CHECK(world.requester.has_all_tokens());
	PeerRecords records_of_node(world.requester.timing(), world.requester.config().link, world.layout.N);
	int heard = 0;
	for (const auto &[to, datagram] : world.network.sent)
		if (to == 0) {
			CHECK(records_of_node.record_datagram(datagram, at(world.now)).is_newer);
			heard++;
		}
	CHECK(heard >= 2);
	CHECK(records_of_node.records().at(world.layout.N).lane.record.first_missing_token_step == 2);
}

// A node says it holds the token after the next too. That one is asked for as soon as the next has come, and is not
// taken before.
TEST(requester_asks_for_one_token_at_a_time)
{
	OneRequester world;
	world.says(0, 5);
	const RequestId request = world.requester.request_id();
	for (int32_t node : { 0, 1, 2 })
		world.wrote(node, request);
	const auto token = [&](int32_t step) {
		std::vector<char> bytes;
		append_int(bytes, 40 + step);
		return encode_piece(make_piece(token_name(request, step), bytes, 0), 0, world.requester.group_id());
	};
	const auto asked_steps = [&] {
		std::vector<int32_t> steps;
		for (const auto &[to, datagram] : world.network.sent)
			for (const Ask &ask : datagram.asks)
				steps.push_back(ask.name.step);
		world.network.sent.clear();
		return steps;
	};
	world.says(0, 6, { RequestReport{ request, 2 } });
	asked_steps();
	const uint64_t retry_interval = world.requester.timing().retry_interval(world.requester.config().link).ns();
	for (int ask = 0; ask < 3; ask++) {
		world.requester.tick(at(world.now += retry_interval));
		CHECK(asked_steps() == std::vector<int32_t>{ 0 });
		world.requester.tick(at(world.now += retry_interval / 2));
		CHECK(asked_steps().empty());
		world.now += retry_interval / 2;
	}
	world.requester.receive_datagram(at(world.now), 0, token(1));
	CHECK(world.requester.tokens().tokens.empty());
	asked_steps();
	world.requester.receive_datagram(at(world.now), 0, token(0));
	CHECK(world.requester.tokens().tokens.entries() == std::vector<int32_t>{ 40 });
	CHECK(asked_steps() == std::vector<int32_t>{ 1 });
	world.requester.receive_datagram(at(world.now), 0, token(1));
	CHECK(world.requester.has_all_tokens());
}

// Whichever of the last stage's nodes will produce it. A node that computes another request will not. Without a
// forecast the candidates are asked one after another.
TEST(requester_asks_the_producer_for_a_token_nobody_holds)
{
	// the one node of the last stage that computes the request; -1: no kept asks, and it is node 6
	for (const int32_t computing_node : { -1, 2, 3, 6, 7 }) {
		OneRequester world;
		if (computing_node >= 0)
			world.requester.set_producer_forecast(will_produce_token);
		world.says(0, 5);
		const RequestId request = world.requester.request_id();
		for (int32_t node : { 0, 1, 2 })
			world.wrote(node, request);
		std::set<int32_t> asked_nodes;
		for (int round = 0; round < 40; round++) {
			for (int32_t node : { 2, 3, 6, 7 }) {
				Datagram datagram;
				datagram.stamp =
					Stamp{ Incarnation{ 1, static_cast<uint32_t>(node) + 10 }, at(world.now) };
				datagram.echo = world.network.last_stamps[node];
				datagram.lowest_free_request_number = request.number + 1;
				datagram.node_record.shard = node % 4;
				datagram.node_record.is_loaded = true;
				const bool computes_this = node == (computing_node < 0 ? 6 : computing_node);
				datagram.lane.request =
					computes_this ? request : RequestId{ request.requester, request.number + 7 };
				world.requester.receive_datagram(
					at(world.now), node, encode(datagram, world.requester.group_id()));
			}
			world.network.sent.clear();
			world.requester.tick(at(world.now +=
				world.requester.timing().retry_interval(world.requester.config().link).ns()));
			for (const auto &[to, datagram] : world.network.sent)
				for (const Ask &ask : datagram.asks)
					// all of them were heard by then
					if (round >= 20 && ask.name == token_name(request, 0))
						asked_nodes.insert(to);
		}
		CHECK(computing_node >= 0 ? asked_nodes == std::set<int32_t>{ computing_node }
					  : asked_nodes.size() >= 4,
			std::format("{}: asked of {}", computing_node, asked_nodes.size()));
	}
}
