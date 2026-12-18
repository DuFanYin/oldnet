// Tests of the settings by name (protocol/settings.h).
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// The settings by name: a number for a number, a whole one for a count, a switch's words; nothing
// else is taken (a value that is not one was 0 before)
void test_settings()
{
	Settings s;
	CHECK(s.checkpoint_every > 0 && s.checkpoint_every <= s.steps_kept);	// a shard that loses all its nodes goes on from a checkpoint
	CHECK(set_setting(s, "quiet_ms", "70") && s.quiet_ms == 70);
	CHECK(set_setting(s, "quiet_ms", "1e9") && s.quiet_ms == 1e9);
	CHECK(!set_setting(s, "partial_timeout_ms", "20") && !set_setting(s, "multicast_max", "60000"));
	CHECK(!set_setting(s, "link_mbit", "10") && !set_setting(s, "datagram_max", "2100"));	// the network's: Link
	CHECK(set_setting(s, "steps_kept", "8") && s.steps_kept == 8);
	CHECK(set_setting(s, "load_retry_ms", "2000") && s.load_retry_ms == 2000);
	CHECK(!set_setting(s, "steps_kept", "8.5") && !set_setting(s, "steps_kept", "1e12") && s.steps_kept == 8);
	CHECK(!set_setting(s, "poll_ms", "") && !set_setting(s, "poll_ms", "abc") && !set_setting(s, "poll_ms", "5x") && s.poll_ms == 1000);
	CHECK(set_setting(s, "relay", "off") && !s.relay && set_setting(s, "relay", "1") && s.relay);
	CHECK(!set_setting(s, "relay", "maybe") && s.relay);
	CHECK(set_setting(s, "slices", "off") && !s.slices && set_setting(s, "parity", "0") && !s.parity &&
	      set_setting(s, "catch_up_hint", "false") && !s.catch_up_hint);
	CHECK(!set_setting(s, "no_such", "1"));
}
