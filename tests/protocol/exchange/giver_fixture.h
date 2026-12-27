// Node 0 of the lane fixture as others ask of it, for the tests of the asks it keeps and of what it gives.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/exchange/give.h"
#include "protocol/exchange/giving.h"
#include "protocol/optimize/kept_asks.h"
#include "tests/protocol/serving/lane_fixture.h"

namespace giver_fixture {

using namespace protocol;

constexpr uint32_t P = piece_bytes;
inline const RequestId r1{ 9, 1 };	// a request the fixture's lane does not compute

// the fixture's terms, with a shard of stage 0 of so many bytes in ranges of `range`, and a link up of so many Mbit/s
inline Terms terms_with(uint64_t range, uint64_t shard_bytes, double up_mbit = Link{}.up_mbit)
{
	Terms t = lane_fixture::OneLane::terms_on(block_layout(2, 1, 5, 1));
	t.range_bytes = range;
	t.model.stages[0].shard_bytes = shard_bytes;
	t.link.up_mbit = up_mbit;
	return t;
}

// Its lane, its storage, its link up, and its giving side, the asks left with it kept. What it puts to its storage to be
// read comes when the test says
struct OneGiver : lane_fixture::OneLane {
	const Timing &times = env.times;
	const Link &link = env.terms.link;
	Evidence ev;
	Placement placement;
	Uplink up;
	Jobs jobs;
	Holdings holdings;
	Giver giver;
	KeptAsks left;
	Self self;
	uint64_t now = s_ns(1);
	explicit OneGiver(Terms t = terms_with(Terms{}.range_bytes, 0), uint64_t longest = 100 * P, Layout l = block_layout(2, 1, 5, 1))
		: OneLane(0, std::move(t), std::move(l)), ev(env.times, env.terms.link, 50), placement(env.graph), up(env.times, env.terms.link, false, longest),
		  jobs(lane, cmp, store), holdings(env, lane, headers, logs, res, placement, store, changes), giver(env, verify, ev, up, holdings),
		  left(env, verify, holdings)
	{
		self.shard = res.shard();
		giver.attach(&left);
	}
	std::map<Name, std::vector<char>> logged;	// what its logs hold, as its storage reads it
	void logs_hold(const LogId &id, const Name &n, std::vector<char> bytes)
	{
		logs.put(id, n, std::make_shared<const std::vector<char>>(bytes), store);
		logged[n] = std::move(bytes);
	}
	void runs()	// its lane computes r, the request itself here, and its shard's weights are loaded
	{
		computes(r);
		self.loaded = true;
	}
	void computes(const RequestId &q)	// its lane computes q, another before it or none
	{
		begins(q);
		has_request(q);
		holdings.run_changed(&jobs);
		giver.run_changed();
	}
	std::set<std::pair<int32_t, Name>> asked;	// who asked for what
	Answer asks(int32_t x, const Name &n, Class of = Class::step, bool ready = false)
	{
		Datagram d;
		d.from = x;
		d.asks = { Ask{ n, 0, 0, ready, of } };
		asked.emplace(x, n);
		return giver.answer(d, self, now).answers.at(0);
	}
	size_t kept(const Give &g) const	// how many of those asks it keeps, each looked for
	{
		return (size_t)std::count_if(asked.begin(), asked.end(), [&](const auto &a) { return g.find(a.second, a.first) != nullptr; });
	}
	std::vector<Name> held_changed()	// ... of the run, since this was last called
	{
		std::vector<Name> held = Changes::take(changes.held);
		for (const Name &n : Changes::take(changes.header))
			held.push_back(n);
		return held;
	}
	// the asks kept are looked at, as a node does when it settles: whom it is to tell that its ask is to be had no more
	std::set<int32_t> looks()
	{
		const std::vector<Name> held = held_changed();
		std::set<int32_t> no_more;
		if (lane.run())
			no_more = giver.kept(Holding::run, held, self, now);
		giver.kept(Holding::weights, Changes::take(changes.read_weights), self, now);
		giver.kept(Holding::logs, Changes::take(changes.read_logs), self, now);
		return no_more;
	}
	std::map<std::pair<int32_t, Name>, std::vector<char>> got;	// the bytes that left, by whom they went to
	// what was put to the storage to be read is read; the asks kept are looked at; what the link takes by the next tick
	// leaves (has: whom each piece went to); and what may be read next is put to the storage
	void goes_on(std::map<int32_t, std::set<Name>> &has)
	{
		for (const auto &[id, n] : std::exchange(store.log_reads, {})) {
			logs.read_done(id, n, true);
			holdings.log_read(n, true, std::vector<char>(logged.at(n)), now);
		}
		for (const Name &n : std::exchange(store.ranges, {})) {
			const uint64_t off = (uint64_t)n.step * env.terms.range_bytes;
			holdings.weights_read(n, true, std::vector<char>((size_t)std::min(env.terms.range_bytes, env.graph.stored_bytes(n) - off), 'a'), now);
		}
		if (lane.run()) {
			jobs.begin();
			for (const auto &[g, step] : std::exchange(store.rows, {})) {
				jobs.made(rows_name(r, g, step), now);
				lane.put_made(rows_name(r, g, step), std::vector<char>(P, 'r'));
			}
		}
		looks();
		for (uint64_t at = now; at != 0 && at < now + times.tick; at = up.wanted_at())	// (called as its link asks, until the next tick)
			up.drain(
				at, [](int32_t) { return false; },
				[&](int32_t to, const Piece &p) {
					up.sent(p.bytes.size(), at);
					has[to].insert(p.name);
					got[{ to, p.name }].insert(got[{ to, p.name }].end(), p.bytes.begin(), p.bytes.end());
				});
		holdings.read(now);
	}
};

}	// namespace giver_fixture
