// Tests of the settings (protocol/base/settings.h): each set by its name, a count only to a whole number; and those that
// follow from the network's facts.
#include "device/network.h"
#include "protocol/base/settings.h"
#include "tests/check.h"

using namespace protocol;

TEST(settings)
{
	Settings s;
	CHECK(set_setting(s, "tick_ms", "5") && s.tick_ms == 5);
	CHECK(set_setting(s, "failure_timeout_ms", "1e4") && s.failure_timeout_ms == 1e4);
	CHECK(set_setting(s, "checkpoint_every", "8") && s.checkpoint_every == 8);
	CHECK(!set_setting(s, "checkpoint_every", "8.5") && !set_setting(s, "checkpoint_every", "eight") && s.checkpoint_every == 8);
	CHECK(!set_setting(s, "poll_ms", "") && !set_setting(s, "poll_ms", "5x") && s.poll_ms == 1000);
	// the network's facts are no settings (device::NetworkSpec), nor are the old protocol's
	CHECK(!set_setting(s, "datagram_max", "1200") && !set_setting(s, "link_up_mbit", "20") && !set_setting(s, "relay", "1"));
	CHECK(!set_setting(s, "no_such", "1"));
	for (const char *n : { "tick_ms", "poll_ms", "failure_timeout_ms", "ask_again_ms", "up_mbit", "loss", "chunk_len", "n_ctx", "checkpoint_every", "attempts_most", "order_asked", "requests_at_once", "requesters_heard", "range_kb",
			       "checkpoint_copies", "asks_kept", "allreduce_slices", "parity", "asked_once", "last_window_once" })
		CHECK(set_setting(s, n, "3"), n);
}

// a value asked has come by a trip each way and a tick (the network's trip: its delay and the jitter's span); the link
// up's rate; the window, what the link up sends in two round trips, in whole 64 KiB (the timetable's, of the link)
TEST(derived_times)
{
	auto window_kb = [](const Settings &s) { return timing_of(s).window(terms_of(s, {}).link) / 1024; };
	device::NetworkSpec net;	// 20 Mbit/s up, 20 ms, 2 ms of jitter
	CHECK(net.trip_ms() == 24);
	Settings s;
	derive_times(s, net);
	CHECK(s.ask_again_ms == 2 * 24 + s.tick_ms && trip_ms(s) == 24 && s.up_mbit == 20);
	CHECK(window_kb(s) == 256);	// 20 Mbit/s for 96 ms: 240 KB
	net.delay_ms = net.jitter_ms = 0;	// a host's own: no trip, the least window
	Settings z;
	derive_times(z, net);
	CHECK(z.ask_again_ms == z.tick_ms && trip_ms(z) == 0 && window_kb(z) == 64);
	net.up_mbit = 100;
	net.delay_ms = 40;
	Settings w;
	derive_times(w, net);
	CHECK(w.up_mbit == 100 && window_kb(w) == 2048 && trip_ms(w) == 40);	// 100 Mbit/s for 160 ms: 2000 KB
}

// the four parts a node is given of the settings: the group's terms with a request's and the link's profile, the
// switches, the timetable. The numbers that go by a peer are of the condition of the link to it
TEST(settings_parts)
{
	Settings s;
	derive_times(s, device::NetworkSpec{});	// 20 Mbit/s up, a trip of 24 ms
	s.requests_at_once = 0;
	s.checkpoint_every = 7;
	s.range_kb = 2;
	s.asks_kept = 0;
	const Terms t = terms_of(s, {});
	CHECK(t.lanes == 1 && t.n_ctx == s.n_ctx && t.range_bytes == 2048 && t.order_asked == s.order_asked && t.requesters_heard == s.requesters_heard);
	CHECK(t.request.checkpoint_every == 7 && t.attempts_most == -1);
	CHECK(t.link.trip_ns == ms_ns(24) && t.link.up_mbit == 20);
	// the two optimizations every node judges alike are the group's; the others a node's own
	CHECK(t.allreduce_slices && t.checkpoint_copies);
	Settings whole = s;
	whole.allreduce_slices = whole.checkpoint_copies = 0;
	CHECK(!terms_of(whole, {}).allreduce_slices && !terms_of(whole, {}).checkpoint_copies);
	const Switches w = switches_of(s);
	CHECK(!w.asks_kept && w.parity && w.asked_once && w.last_window_once);
	const Timing times = timing_of(s);
	CHECK(times.tick == ms_ns(s.tick_ms) && times.poll == ms_ns(s.poll_ms) && times.timeout == ms_ns(s.failure_timeout_ms));
	CHECK(times.ask_again(t.link) == ms_ns(s.ask_again_ms) && times.quiet_after(t.link) == 4 * ms_ns(s.ask_again_ms) && times.crossing(t.link) == ms_ns(48));
	CHECK(times.window(t.link) == 256 * 1024 && times.on_link(t.link, 1000 - device::ip_udp_header_bytes) == 400000);	// 1000 bytes at 20 Mbit/s
	// a link twice as long and half as fast: answers take longer, the window is the same bytes
	const Link far{ 2 * t.link.trip_ns, t.link.up_mbit / 2 };
	CHECK(times.ask_again(far) == ms_ns(96) + times.tick && times.window(far) == times.window(t.link) && times.on_link(far, 0) == 2 * times.on_link(t.link, 0));
	// the pieces a parity is of: a datagram of the smallest MTU takes 512 us on the link, a repair an ask's 73 ms and two
	// trips; with one datagram in a thousand lost, sqrt(2 x 0.512 / (1e-6 x 121)), 91. Ten times the loss, a tenth of
	// them; none lost, as many as a parity may be of; every other one, each piece again
	CHECK(t.link.loss == 0.001 && times.on_link(t.link, device::min_mtu - device::ip_udp_header_bytes) == 512000 && times.run(t.link) == 91);
	CHECK(times.run(Link{ t.link.trip_ns, t.link.up_mbit, 0.01 }) == 9 && times.run(Link{ t.link.trip_ns, t.link.up_mbit, 0 }) == parity_most);
	CHECK(times.run(Link{ t.link.trip_ns, t.link.up_mbit, 0.5 }) == 1);
	// what no step waits for is asked again after as much longer as a step's values take of a link up, on the busiest
	// stage: two stages of two shards, chunks of eight tokens, an all-reduce of 100 bytes a token on stage 0 and its
	// handoff of 400, whole: to one other node and to two; and what it hands on, 300 a token, to one of the next stage.
	// Stage 1 gives the head's input, 500, of a step's last token alone, to one of stage 0; 20 Mbit/s. Without them, as any other
	Terms two = t;
	two.model = ModelShape(2);
	two.model.stages[0].allreduces = { AllreduceBytes{ 0, 100 } };
	two.model.stages[0].handoff = AllreduceBytes{ 0, 400 };
	two.model.stages[0].handed_bytes = 300;
	two.model.stages[1].handed_bytes = 500;
	s.chunk_len = 8;
	const double up = device::wire_bytes(800) + 2 * device::wire_bytes(3200) + device::wire_bytes(2400);
	CHECK(step_up_bytes(2, two, 0, 8) == up && step_up_bytes(2, two, 1, 8) == device::wire_bytes(500) && step_up_most(2, two, 8) == up && step_up_most(2, t, 8) == 0);
	const Timing on = timing_of(s, 2, two);
	CHECK(on.step_up == (uint64_t)(up * 400) && on.tick == times.tick);
	// a value is asked for again as soon, whatever it is wanted for; two words of a node are compared so far apart that it
	// has sent something of the class, which takes that long more where a step's values go first
	CHECK(on.ask_again(t.link) == times.ask_again(t.link) && on.read_kept(t.link) == 2 * on.ask_again(t.link) && on.said_still(t.link) == times.said_still(t.link));
	CHECK(on.sends_one(t.link, Class::step) == times.sends_one(t.link, Class::step) && on.sends_one(t.link, Class::step) < on.ask_again(t.link) - t.link.trip_ns &&
	      on.sends_one(t.link, Class::bulk) == on.sends_one(t.link, Class::step) + on.step_up && on.sends_one(t.link, Class::spare) == on.sends_one(t.link, Class::bulk));
}
