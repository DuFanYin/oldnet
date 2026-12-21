// Tests of the settings by name (protocol/settings.h).
#include <cmath>

#include "tests/protocol/harness.h"

using namespace protocol;

// The settings by name: a number for a number, a whole one for a count, a switch's words; nothing
// else is taken (a value that is not one was 0 before)
TEST(settings)
{
	Settings s;
	CHECK(s.checkpoint_every > 0 && s.checkpoint_every <= s.retention_steps);	// a shard that loses all its nodes goes on from a checkpoint
	CHECK(set_setting(s, "missing_timeout_ms", "70") && s.missing_timeout_ms == 70);
	CHECK(set_setting(s, "missing_timeout_ms", "1e9") && s.missing_timeout_ms == 1e9);
	CHECK(!set_setting(s, "partial_timeout_ms", "20") && !set_setting(s, "multicast_max", "60000"));
	CHECK(!set_setting(s, "link_mbit", "10") && !set_setting(s, "datagram_max", "2100"));	// the network's: Link
	CHECK(set_setting(s, "retention_steps", "8") && s.retention_steps == 8);
	CHECK(set_setting(s, "load_retry_ms", "2000") && s.load_retry_ms == 2000);
	CHECK(!set_setting(s, "retention_steps", "8.5") && !set_setting(s, "retention_steps", "1e12") && s.retention_steps == 8);
	CHECK(!set_setting(s, "poll_ms", "") && !set_setting(s, "poll_ms", "abc") && !set_setting(s, "poll_ms", "5x") && s.poll_ms == 1000);
	CHECK(set_setting(s, "relay", "off") && !s.relay && set_setting(s, "relay", "1") && s.relay);
	CHECK(!set_setting(s, "relay", "maybe") && s.relay);
	CHECK(set_setting(s, "slices", "off") && !s.slices && set_setting(s, "parity", "0") && !s.parity &&
	      set_setting(s, "catch_up_hint", "false") && !s.catch_up_hint);
	CHECK(!set_setting(s, "no_such", "1"));
}

// The times that follow from the link (derive_times): the missing timeout, its default (the nodes that make a value,
// within it of each other) or, where more, the jitter's span (0 to twice its mean) and the most datagrams a node's run
// puts between two of one value's to one taker (a partial sum's slices to the other P - 1 ranks, each datagram_copies
// times) at the link's rate up; a message's trip, one way and the jitter's span; a push's bytes at the rate up
TEST(derived_times)
{
	const Link k;	// the specification's: 20 Mbit up, 20 ms one way, a jitter of 2 ms on average
	const double least = Settings{}.missing_timeout_ms;
	const double datagram_ms = (double)k.wire_bytes((uint64_t)k.piece_max()) * 8 / 20e3;	// a value's piece on the link up, its headers too
	Settings s;
	derive_times(s, k, 3);	// the network's 7.0 ms
	CHECK(s.missing_timeout_ms == least && s.trip_ms == 24 && s.trip_mbit == 20);
	derive_times(s, k, 16);	// within the default: a piece leaves room for its parity's bytes and a relay's header (piece_max)
	CHECK(s.missing_timeout_ms == least && 4 + 2 * 16 * datagram_ms < least);
	derive_times(s, k, 32);
	CHECK(s.missing_timeout_ms > least && std::abs(s.missing_timeout_ms - (4 + 2 * 32 * datagram_ms)) < 1e-6);
	s.datagram_copies = 1;
	derive_times(s, k, 32);	// as with 16 and two copies
	CHECK(s.missing_timeout_ms == least && 4 + 32 * datagram_ms < least);
	derive_times(s, k, 64);
	CHECK(std::abs(s.missing_timeout_ms - (4 + 64 * datagram_ms)) < 1e-6);
}
