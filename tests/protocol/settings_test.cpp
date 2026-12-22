// Tests of the settings (protocol/settings.h): each set by its name, a count only to a whole number; and those that
// follow from the network's facts.
#include "device/network.h"
#include "protocol/settings.h"
#include "tests/check.h"

using namespace protocol;

TEST(settings)
{
	Settings s;
	CHECK(set_setting(s, "tick_ms", "5") && s.tick_ms == 5);
	CHECK(set_setting(s, "failure_timeout_ms", "1e4") && s.failure_timeout_ms == 1e4);
	CHECK(set_setting(s, "retention_steps", "8") && s.retention_steps == 8);
	CHECK(!set_setting(s, "retention_steps", "8.5") && !set_setting(s, "retention_steps", "eight") && s.retention_steps == 8);
	CHECK(!set_setting(s, "poll_ms", "") && !set_setting(s, "poll_ms", "5x") && s.poll_ms == 1000);
	// the network's facts are no settings (device::NetworkSpec), nor are the old protocol's
	CHECK(!set_setting(s, "datagram_max", "1200") && !set_setting(s, "link_up_mbit", "20") && !set_setting(s, "relay", "1"));
	CHECK(!set_setting(s, "no_such", "1"));
	for (const char *n : { "tick_ms", "poll_ms", "failure_timeout_ms", "ask_again_ms", "up_mbit", "retention_steps", "steps_in_flight",
			       "chunk_len", "n_ctx", "checkpoint_every", "attempts_most", "order_asked", "requests_at_once", "requesters_heard", "window_kb", "range_kb" })
		CHECK(set_setting(s, n, "3"), n);
}

// a value asked has come by a trip each way and a tick (the network's trip: its delay and the jitter's span); the link
// up's rate; the window, what the link up sends in two round trips, in whole 64 KiB
TEST(derived_times)
{
	device::NetworkSpec net;	// 20 Mbit/s up, 20 ms, 2 ms of jitter
	CHECK(net.trip_ms() == 24);
	Settings s;
	derive_times(s, net);
	CHECK(s.ask_again_ms == 2 * 24 + s.tick_ms && trip_ms(s) == 24 && s.up_mbit == 20);
	CHECK(s.window_kb == 256);	// 20 Mbit/s for 96 ms: 240 KB
	net.delay_ms = net.jitter_ms = 0;	// a host's own: no trip, the least window
	Settings z;
	derive_times(z, net);
	CHECK(z.ask_again_ms == z.tick_ms && trip_ms(z) == 0 && z.window_kb == 64);
	net.up_mbit = 100;
	net.delay_ms = 40;
	Settings w;
	derive_times(w, net);
	CHECK(w.up_mbit == 100 && w.window_kb == 2048 && trip_ms(w) == 40);	// 100 Mbit/s for 160 ms: 2000 KB
}
