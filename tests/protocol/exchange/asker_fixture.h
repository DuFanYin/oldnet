// A node of a few on two stages as it asks for what it lacks: for the tests of whom it asks, when, and for what.
#pragma once
#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/evidence/peers.h"
#include "protocol/exchange/asking.h"
#include "protocol/optimize/kept_asks.h"
#include "protocol/serving/jobs.h"
#include "tests/protocol/exchange/peers_fixture.h"
#include "tests/protocol/serving/lane_fixture.h"

namespace asker_fixture {

using namespace protocol;

// Its lane, its storage, what it hears of the others, and its asking side, the asks it leaves with others kept. Time goes
// on as the test says; what another says takes no time to come
struct OneAsker : lane_fixture::OneLane {
	const Timing &times = env.times;
	const uint64_t again = times.ask_again(env.terms.link);
	std::vector<int32_t> changed;
	Peers peers;
	Jobs jobs;
	Asker asker;
	LeftAsks left;
	uint64_t now = s_ns(1);
	explicit OneAsker(int id = 1, const Layout &l = block_layout(2, 1, 8, 1)) : OneAsker(id, l, terms_on(l)) {}
	OneAsker(int id, const Layout &l, const Terms &t)
		: OneLane(id, t, l), peers(env, changed), jobs(lane, cmp, store),
		  asker(env, verify, peers.ev, peers.placement, peers.hearsay, res, store, headers, lane, changes), left(env, peers.ev, lane, headers, asker)
	{
		asker.attach(&left);
	}
	void runs()	// its lane computes r, from its start: the request itself is here, its shard's weights are loaded
	{
		loads();
		computes(r);
	}
	void computes(const RequestId &q)	// ... or q, another before it or none
	{
		begins(q);
		has_request(q);
		asker.run_changed(&jobs);
		goes_on();
	}
	void goes_on()	// its lane does what it can
	{
		std::optional<Name> rows;
		while (lane.next(rows)) {
		}
	}
	// node x says, of the request computed here: its KV cache is after step `cache`, its log put through step `log_to`; it
	// heard this node just now.
	// alive: it heard that node just before
	void says(int32_t x, int32_t cache, int32_t log_to = EMPTY, int32_t alive = -1)
	{
		peers_fixture::says(peers, lane.run() ? lane.request() : r, log_to, x, layout.home(x), cache, now, now, -1, alive);
	}
	Datagram of(int32_t x) const	// a datagram of x, in the life it says all else in
	{
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ peers_fixture::life_of(x), now };
		d.echo = Stamp{ peers.ev.life, now };
		return d;
	}
	void answers(int32_t x, const Name &n, bool held, bool kept = false)
	{
		Datagram d = of(x);
		d.answers = { Answer{ n, held, 0, false, kept } };
		asker.answered(d);
	}
	void comes(int32_t x, const Name &n, uint32_t size, uint32_t k = 0, uint8_t parity = 0)	// piece k of so many bytes, of x
	{
		asker.take(Piece{ n, k * piece_bytes, size, std::vector<char>(piece_bytes, 'x'), parity }, x, peers_fixture::life_of(x), now);
	}
	Asks asks()	// what it says now, as a node does when it settles
	{
		if (lane.run())
			lane.note_stopped(now);
		Changes since = std::exchange(changes, {});
		since.held.insert(since.held.end(), since.header.begin(), since.header.end());
		since.peers = peers.take_changed(now);
		return asker.ask(since, true, now);
	}
};

// of what it said, the asks for n: of whom, in order
inline std::vector<int32_t> of_whom(const Asks &said, const Name &n)
{
	std::vector<int32_t> out;
	for (const Asks::Saying &s : said.all)
		if (s.ask && s.ask->name == n)
			out.push_back(s.to);
	return out;
}
// ... the names asked of x
inline std::set<Name> asked_of(const Asks &said, int32_t x)
{
	std::set<Name> out;
	for (const Asks::Saying &s : said.all)
		if (s.ask && s.to == x)
			out.insert(s.ask->name);
	return out;
}

}	// namespace asker_fixture
