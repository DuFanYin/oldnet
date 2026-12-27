// Tests of the asking side (protocol/exchange/asking.h): which of its holdings takes a piece that comes, and how what it
// says is put in datagrams.
#include <cstdint>
#include <format>
#include <vector>

#include "protocol/exchange/asking.h"
#include "protocol/serving/jobs.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

// A piece that comes is a holding's to take by its name: of no request, the weights'; the request itself or a token
// its headers hold not, the headers'; of the request the lane computes, held neither by the run nor by its header, the
// run's. A token the run waits for is both the headers' and the run's
TEST(asking_which_holding_takes_a_piece)
{
	OneLane w;
	const RequestId other{ 6, 1 };	// a request its lane does not compute
	const auto who = [&](const Name &n) {
		std::vector<Holding> out;
		for (Holding h : { Holding::weights, Holding::logs, Holding::run })
			if (takes(h, n, w.lane, w.headers))
				out.push_back(h);
		return out;
	};
	const Name handed = handed_name(w.r, 0, 1), token = token_name(w.r, 1);
	CHECK(who(weights_name(0, 0)) == std::vector<Holding>{ Holding::weights } && who(tables_name(0, 0)) == std::vector<Holding>{ Holding::weights });
	CHECK(who(handed).empty() && who(request_name(w.r)) == std::vector<Holding>{ Holding::logs });	// (no run)
	w.begins();
	CHECK(who(handed) == std::vector<Holding>{ Holding::run } && who(handed_name(other, 0, 1)).empty());
	CHECK(who(request_name(w.r)) == (std::vector<Holding>{ Holding::logs, Holding::run }) && who(token) == (std::vector<Holding>{ Holding::logs, Holding::run }));
	CHECK(who(token_name(other, 1)) == std::vector<Holding>{ Holding::logs });
	w.has_request();
	CHECK(who(request_name(w.r)).empty());	// (its header has it)
	w.lane.put(handed, encode_handed({ 7 }, std::vector<char>{ 'h' }));
	CHECK(who(handed).empty());
}

// What is to be said goes to each node in datagrams (say_in_datagrams). One is begun for a node at the first thing said to
// it, a node touched alone too, with the header its node gives; an ask that fits no more sends it and begins another;
// the last to each node leaves at the end, the nodes in their order. Each says that it asks. The word that a node's asks
// are as before goes in the last datagram to it, in place of the asks of its names there: not of those in a datagram
// that left, not of an ask for what is ready alone, nor of one that says a loss
TEST(asking_says_its_asks_in_datagrams)
{
	const RequestId r{ 9, 1 };
	struct Sent {
		int32_t to;
		Datagram d;
	};
	std::vector<Sent> sent;
	int heads = 0;
	const auto head = [&](int32_t to) {
		heads++;
		Datagram d;
		d.self.shard = to;	// (told apart by it)
		return d;
	};
	const auto send = [&](int32_t to, Datagram &&d) { sent.push_back(Sent{ to, std::move(d) }); };
	const auto ask = [&](int32_t step, bool ready = false, bool lost = false) { return Ask{ handed_name(r, 0, step), 0, 100, ready, Class::step, lost }; };
	const size_t fit = (datagram_bytes - header_size(Datagram{})) / ask_bytes;	// the asks one datagram takes
	const auto steps = [](const Datagram &d) {
		std::vector<int32_t> out;
		for (const Ask &a : d.asks)
			out.push_back(a.name.step);
		return out;
	};
	const auto run = [](int32_t from, size_t n) {
		std::vector<int32_t> out;
		for (size_t k = 0; k < n; k++)
			out.push_back(from + (int32_t)k);
		return out;
	};
	{	// to node 5 two datagrams' asks and one more; among them one to node 3, and node 4 touched
		Asks asks;
		asks.touch(4);
		for (size_t k = 0; k < 2 * fit + 1; k++) {
			asks.say(5, ask((int32_t)k));
			if (k == 0)
				asks.say(3, ask(9000));
		}
		say_in_datagrams(std::move(asks), head, send);
		CHECK(sent.size() == 5 && heads == 5, std::format("{} sent, {} heads", sent.size(), heads));
		if (sent.size() != 5)
			return;
		std::vector<int32_t> to;
		for (const Sent &s : sent) {
			to.push_back(s.to);
			CHECK(s.d.asking && s.d.self.shard == s.to && !s.d.as_before && header_size(s.d) <= datagram_bytes);
		}
		CHECK(to == (std::vector<int32_t>{ 5, 5, 3, 4, 5 }));
		CHECK(steps(sent[0].d) == run(0, fit) && steps(sent[1].d) == run((int32_t)fit, fit) && steps(sent[4].d) == run((int32_t)(2 * fit), 1));
		CHECK(steps(sent[2].d) == std::vector<int32_t>{ 9000 } && sent[3].d.asks.empty());
	}
	{	// as before, of steps 0 to 2: of step 0 an ask left in a datagram full, and one in the last
		sent.clear();
		Asks asks;
		for (size_t k = 0; k < fit; k++)
			asks.say(5, ask((int32_t)k));
		for (const Ask &a : { ask(0), ask(1, true), ask(2, false, true), ask(3) })
			asks.say(5, a);
		asks.say(6, ask(0));
		const AsBefore word{ 3, 77 };
		asks.as_before[5] = Waiting::Same{ word, { ask(0).name, ask(1).name, ask(2).name } };
		say_in_datagrams(std::move(asks), head, send);
		CHECK(sent.size() == 3);
		if (sent.size() != 3)
			return;
		CHECK(sent[0].to == 5 && steps(sent[0].d) == run(0, fit) && !sent[0].d.as_before);
		CHECK(sent[1].to == 5 && sent[1].d.as_before == word && sent[1].d.asks == (std::vector<Ask>{ ask(1, true), ask(2, false, true), ask(3) }));
		CHECK(sent[2].to == 6 && steps(sent[2].d) == std::vector<int32_t>{ 0 } && !sent[2].d.as_before);
	}
}
