// Tests of Liveness (protocol/membership/liveness.h).
#include "protocol/membership/liveness.h"
#include "tests/check.h"
#include "tests/protocol/times.h"

using namespace protocol;

namespace {

const uint64_t failure_timeout = 4000, answer_time = 50, refresh_interval = 1000;
// no tick: an answer takes the one-way delay there and back
const Timing timing{ ns(0), ns(refresh_interval), ns(failure_timeout) };
const Link link{ ns(answer_time / 2), 20 };

Datagram datagram_from(int32_t node, uint64_t stamp, uint64_t echo, int32_t kv_cache_step)
{
	Datagram datagram;
	datagram.sender = node;
	datagram.stamp = Stamp{ Incarnation{ 1, 5 }, at(stamp) };
	datagram.echo = Stamp{ Incarnation{}, at(echo) };
	datagram.node_record.shard = 2;
	datagram.lane.record.kv_cache_step = kv_cache_step;
	return datagram;
}

const uint64_t any_time = 0;  // for datagrams whose arrival time the test does not read

}  // namespace

// A requester heard once per refresh interval is enough to count as hearing others. After a silence of isolated_after
// the count begins anew; a shorter silence changes nothing.
TEST(liveness_counts_a_timeout_only_while_it_hears_others)
{
	const Timing default_timing;
	const Link link;
	const uint64_t start = common::ms_to_ns(5000),
		       interval = (default_timing.refresh_interval + default_timing.tick_interval).ns();
	const auto make_liveness = [&] { return Liveness(default_timing, link, 10); };
	const auto count_failed = [](const Liveness &liveness, uint64_t now) {
		int count = 0;
		for (int32_t node = 0; node < 10; node++)
			count += liveness.is_failed(node, at(now));
		return count;
	};
	Liveness connected_by_requester = make_liveness();
	const uint64_t first = start + common::ms_to_ns(30);
	uint64_t last = first;
	for (uint64_t time = first; at(time) < at(first) + default_timing.failure_timeout; time += interval) {
		CHECK(count_failed(connected_by_requester, time) == 0);
		connected_by_requester.record_datagram(datagram_from(10, time, time - 1, 0), at(last = time));
	}
	CHECK(count_failed(connected_by_requester, first + default_timing.failure_timeout.ns() - 1) == 0 &&
		count_failed(connected_by_requester, first + default_timing.failure_timeout.ns()) == 10);
	// It falls silent, and a datagram without an echo does not end the silence.
	const uint64_t isolated_at = (at(last) + connected_by_requester.isolated_after()).ns();
	CHECK(count_failed(connected_by_requester, isolated_at - 1) == 10 &&
		count_failed(connected_by_requester, isolated_at) == 0 &&
		count_failed(connected_by_requester, isolated_at + 9 * default_timing.failure_timeout.ns()) == 0);
	connected_by_requester.record_datagram(datagram_from(3, isolated_at, 0, 0), at(isolated_at + 1));
	CHECK(count_failed(connected_by_requester, isolated_at + 1) == 0);

	Liveness connected_late = make_liveness();
	const uint64_t heard_at = start + common::ms_to_ns(10000);
	CHECK(count_failed(connected_late, heard_at) == 0);
	for (uint64_t time = heard_at; at(time) <= at(heard_at) + default_timing.failure_timeout;
		time += default_timing.gossip_interval.ns()) {
		connected_late.record_datagram(datagram_from(1, time, time - 1, 0), at(time));
		// node 1 is alive
		CHECK(count_failed(connected_late, time) ==
			(time < heard_at + default_timing.failure_timeout.ns() ? 0 : 9));
	}

	// After a cut as long as isolated_after the timeout runs from when it hears again; after a shorter one, from
	// when the nodes were known alive.
	for (const uint64_t isolated_for :
		{ connected_late.isolated_after().ns(), connected_late.isolated_after().ns() - 1 }) {
		Liveness liveness = make_liveness();
		for (int32_t node = 0; node < 10; node++)
			liveness.record_datagram(datagram_from(node, first, first, 0), at(first));
		const uint64_t heard_again = first + isolated_for,
			       since = ns(isolated_for) == liveness.isolated_after() ? heard_again : first;
		uint64_t time = heard_again;
		for (; at(time) < at(since) + default_timing.failure_timeout;
			time += default_timing.gossip_interval.ns()) {
			liveness.record_datagram(datagram_from(1, time, time, 0), at(time));
			CHECK(count_failed(liveness, time) == 0);
		}
		liveness.record_datagram(datagram_from(1, time, time, 0), at(time));
		CHECK(count_failed(liveness, since + default_timing.failure_timeout.ns()) == 9);
	}
}

// By its own datagram a node was alive at the stamp it echoes; by another node's, at that stamp less the age it gives.
TEST(liveness_keeps_the_latest_time_a_node_was_alive)
{
	Liveness liveness(timing, link, 10);
	const uint64_t unit = age_unit.ns();
	const uint64_t start = 1000 * unit;
	// a requester, so that this node hears others from here on
	liveness.record_datagram(datagram_from(10, 1, start, 0), at(start));
	liveness.record_datagram(datagram_from(5, 100, 0, 3), at(start + 8));
	CHECK(liveness.last_known_alive(5) == no_time);
	liveness.record_datagram(datagram_from(5, 101, start + 7, 3), at(start + 8));
	CHECK(liveness.last_known_alive(5) == at(start + 7));
	Liveness hearing = liveness;
	for (uint64_t time = start + refresh_interval; time <= start + failure_timeout; time += refresh_interval)
		hearing.record_datagram(datagram_from(10, time, time, 0), at(time));
	CHECK(!hearing.is_failed(5, at(start + 7 + failure_timeout - 1)) &&
		hearing.is_failed(5, at(start + 7 + failure_timeout)));
	// Node 6 tells of nodes 4 to 8, echoing start + 9. Its news of node 5 is older than node 5's own, and it does
	// not know node 8.
	Datagram datagram = datagram_from(6, 50, start + 9, 0);
	datagram.first_age_node = 4;
	datagram.liveness_ages = { 2, 1, 0, 0, age_unknown };
	liveness.record_datagram(datagram, at(any_time));
	CHECK(liveness.last_known_alive(4) == at(start + 9 - 2 * unit));
	CHECK(liveness.last_known_alive(5) == at(start + 7));
	CHECK(liveness.last_known_alive(6) == at(start + 9));
	CHECK(liveness.last_known_alive(7) == at(start + 9));
	CHECK(liveness.last_known_alive(8) == no_time);
	// The same without an echo changes nothing. One that comes late, echoing an earlier stamp, takes nothing back.
	datagram.echo.time = no_time;
	datagram.stamp.time = at(60);
	datagram.liveness_ages = { 0, 0, 0, 0, 0 };
	liveness.record_datagram(datagram, at(any_time));
	datagram.echo.time = at(start + 1);
	datagram.liveness_ages = { 3, 3, 3, 3, 3 };
	liveness.record_datagram(datagram, at(any_time));
	CHECK(liveness.last_known_alive(4) == at(start + 9 - 2 * unit) &&
		liveness.last_known_alive(7) == at(start + 9) &&
		liveness.last_known_alive(8) == at(start + 1 - 3 * unit));
	// What it tells: itself alive now, a part of a unit as a whole one, an age too long for a byte as unknown.
	const uint64_t now = start + 9 + 3 * unit;
	const std::vector<uint8_t> column = liveness.make_liveness_ages(3, 9, at(now));
	CHECK(column == (std::vector<uint8_t>{ age_unknown, 5, 4, 3, 3, 7, 0 }));
	CHECK(liveness.make_liveness_ages(3, 9, at(start + 300 * unit)) ==
		(std::vector<uint8_t>{
			age_unknown, age_unknown, age_unknown, age_unknown, age_unknown, age_unknown, 0 }));
	// One hop further: a node that hears this column has no node alive later than this one has.
	Liveness other(timing, link, 10);
	// it echoes what `other` sent at 40 units by its own clock, at or before `now` here
	Datagram forwarded = datagram_from(9, 1, 40 * unit, 0);
	forwarded.first_age_node = 3;
	forwarded.liveness_ages = column;
	other.record_datagram(forwarded, at(any_time));
	for (int32_t node = 4; node < 9; node++)
		CHECK(40 * unit - other.last_known_alive(node).ns() >= now - liveness.last_known_alive(node).ns() &&
			40 * unit - other.last_known_alive(node).ns() <
				now - liveness.last_known_alive(node).ns() + unit);
}
