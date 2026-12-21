// Tests of a node's link (protocol/link.h): its link up, which everything its device sends waits for.
#include "tests/protocol/harness.h"

using namespace protocol;

// A datagram each: a message's data datagram_max bytes at most, a relay's a message and its header (device/network.h).
// A longer one is its encoder's defect: said WRONG by the endpoint that sends it, and sent all the same
TEST(datagram_most)
{
	Cap net;
	Uplink up(default_link);
	const size_t max = (size_t)default_link.datagram_max;
	Msg most = make_msg(MsgKind::record, 0, 0, 0, 0);
	most.data.assign(max, 1);
	Msg inner = make_msg(MsgKind::value, 1, 0, 0, 0);
	inner.data.assign(max, 2);
	Msg relay = make_msg(MsgKind::relay, 0, 0, 0, 0);
	relay.data = pack_inner(inner);
	CHECK(relay.data.size() == max + (size_t)default_link.header_bytes);
	up.put(net, 1, std::move(most));
	up.put(net, 2, std::move(relay));
	CHECK(!net.logged("WRONG"));
	Msg over = make_msg(MsgKind::record, 0, 0, 0, 0);
	over.data.assign(max + 1, 3);
	up.put(net, 3, std::move(over));
	CHECK(net.logged("WRONG: a record of"));
	for (uint64_t t = 1; up.waiting(); t += ns_per_ms)
		up.pace(t);
	CHECK(net.sent_so_far().size() == 3);
}

namespace {

// A link up alone on a device, as its endpoint's events drive it (protocol/node/node.h, Event): each wake lets go what
// may go and asks the next (Uplink::pace); the runtime's own reckoning of the link checks what it says. pieces_to's runs,
// kept: those it gave the network at once
struct Alone : Cap {
	Uplink up{ default_link };
	std::vector<std::pair<int, int>> runs;	// a value's pieces given together: (first, last)
	Alone()
	{
		attach(this, [this](uint64_t t) { go(t); }, up, default_link);
	}
	~Alone() { detach(this); }
	void pieces_to(int to, const PieceRun &r) override
	{
		runs.emplace_back(r.first, r.last);
		Cap::pieces_to(to, r);
	}
	void go(uint64_t t)
	{
		if (const uint64_t w = up.pace(t))
			wake_at(w);
	}
	// an event at t: what it queued goes as the link takes it (an event's end, Node::Event)
	void event(uint64_t t)
	{
		at(t);
		go(t);
	}
};

Msg small(int k)
{
	Msg m = make_msg(MsgKind::record, 0, 0, 0, 0);
	m.data.assign(100, (char)k);
	return m;
}

}	// namespace

// The order it lets go in: lane now as queued, a later one too ahead of every piece; then a checkpoint's or a KV cache's
// pieces: those asked for (an answer) ahead of a pushed copy's, the copies by the order begun
TEST(link_up_order)
{
	Alone a;
	const BulkId answer{ 1, ValueName{ v_checkpoint, 0, 0, 2 }, 5 }, first{ 1, ValueName{ v_checkpoint, 0, 0, 4 }, 6 },
		     second{ 1, ValueName{ v_checkpoint, 0, 0, 4 }, 7 };
	a.up.push_begun(first);
	a.up.push_begun(second);
	auto piece = [&](const BulkId &g, int i) {
		Msg m = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		m.data.assign(default_link.piece_max(), (char)i);
		a.up.add(a, g, std::get<2>(g), std::move(m), i);
	};
	a.up.put(a, 1, small(1));
	piece(second, 0);
	piece(first, 0);
	piece(answer, 0);
	a.up.put(a, 2, small(2));
	a.event(1 * S);
	a.settle();
	std::vector<int> to;
	for (const auto &[x, m] : a.sent())
		to.push_back(x);
	CHECK(to == (std::vector<int>{ 1, 2, 5, 6, 7 }));
}

// A segment at a time: nothing it lets go leaves the link more than a segment (and the datagram that crosses its end)
// after it was let go, so the kernel holds that much at most; woken as it asks, it lets go the next before the link is
// free, so the link never idles while some waits: what it let go leaves back to back. Its reckoning of when the link is
// free (free_at) is the link's; it asks to be woken half a segment before then. A value's pieces to one endpoint go
// together: in runs, in order
TEST(link_up_segment)
{
	Alone a;
	const uint64_t t = 1 * S;
	uint64_t all = 0;	// the link's time of what lane now holds
	for (int k = 0; k < 40; k++) {
		a.up.put(a, 1, small(k));
		all += default_link.up_ns(100);
	}
	const std::vector<char> value(20 * (size_t)default_link.piece_max(), 3);
	Msg v = make_msg(MsgKind::value, 1, 0, 0, 0);
	name_value(v.h, ValueName{ v_hidden, 0, 0, 3 });
	a.up.put_run(a, 2, PieceRun::of(v.h, bytes_of(std::vector<char>(value)), (size_t)default_link.piece_max()));
	for (int i = 0; i < 20; i++)
		all += default_link.up_ns(default_link.piece_max());
	CHECK(a.up.free_at(t) == t + all);
	a.event(t);
	CHECK(a.up.free_at(t) == t + all && !a.wakes.empty() && a.wakes.back() + segment_ns / 2 == a.link_free());
	a.settle();
	const auto &out = a.sent();
	CHECK(out.size() == 60 && a.link_free() == t + all);
	for (size_t i = 0; i < out.size(); i++) {
		CHECK(a.left_at(i) - a.sent_at(i) <= segment_ns + default_link.up_ns(default_link.datagram_max));
		if (i)
			CHECK(a.left_at(i) - a.left_at(i - 1) == default_link.up_ns(out[i].second.data.size()));
	}
	int next = 0;
	for (const auto &[first, last] : a.runs) {
		CHECK(first == next && last > first);
		next = last;
	}
	CHECK(next == 20 && a.runs.size() < 20);
}

// What waits finds the link up idle only when the pace that lets it go comes after the link is free (UplinkCounts): a
// pace 2 ms late leaves it idle 2 ms, once; what an event queues while the link is idle, nothing waiting before, is no
// idling; nor a pace with nothing waiting. Woken as it asks, it never idles
TEST(link_up_idle)
{
	Cap c;
	Uplink up{ default_link };
	const uint64_t t = 1 * S;
	for (int k = 0; k < 40; k++)	// some 3.4 ms of the link: more than a segment
		up.put(c, 1, small(k));
	const uint64_t w = up.pace(t);	// the event's end: the link was idle, nothing waited
	CHECK(up.counts().link_idled == 0 && w > t);
	const uint64_t late = w + segment_ns / 2 + 2000000;	// 2 ms after the link is free
	uint64_t at = up.pace(late);
	CHECK(at > late && up.counts().link_idled == 1 && up.counts().link_idle_ns == 2000000);
	while (at)
		at = up.pace(at);
	CHECK(up.waiting() == 0 && up.counts().link_idled == 1 && up.counts().link_idle_ns == 2000000);
	CHECK(up.pace(late + 1 * S) == 0 && up.counts().link_idled == 1);
}
