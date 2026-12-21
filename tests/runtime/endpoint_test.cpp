// Tests of an endpoint and its loop (runtime/endpoint.h, loop.h): the loop's passes, its wakes, a requester's address, a device's
// endpoints.
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "tests/runtime/harness.h"
#include "device/clock.h"
#include "gguf.h"
#include "runtime/node/budget.h"
#include "model/model.h"
#include "protocol/reduce.h"
#include "protocol/relay.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/run_plan.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

// a message to itself comes in the loop's next pass, not inside the call that sends it
TEST(to_itself)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port() });
	HostDevice dev(loop, CoreCosts{});
	std::vector<Msg> got;
	Endpoint a(plan, { at_of(plan, 0) }, loop, dev, test_bufs(plan));
	a.start([&](int, Msg &&m) { got.push_back(std::move(m)); }, [] {});
	a.way_out(0).datagram(0, numbered(5, 10));
	CHECK(got.empty());
	CHECK(run_until(loop, 1, [&] { return got.size() == 1; }));
	CHECK(intact(got[0], 5, 10) && a.counts(0).out_udp == 0);
}

// a node's datagrams that wait for its link up (NodeNetwork::wake_at): the call comes at the time asked or a little after,
// in a pass of the loop, which wakes for it between its ticks; each time asked, a call
TEST(wake_at)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port() });
	HostDevice dev(loop, CoreCosts{});
	Endpoint a(plan, { at_of(plan, 0) }, loop, dev, test_bufs(plan));
	std::vector<uint64_t> woken;
	a.start([](int, Msg &&) {}, [&] {
		woken.push_back(device_ns());
		if (woken.size() == 2)
			loop.stop();
	});
	const uint64_t t0 = device_ns();
	a.way_out(0).wake_at(t0 + 60000000);
	a.way_out(0).wake_at(t0 + 20000000);
	loop.run(10000000000ULL, [] {});	// a tick each 10 s: not what wakes it
	CHECK(woken.size() == 2 && woken[0] >= t0 + 20000000 && woken[1] >= t0 + 60000000 && since(t0) < 2);
}

// A requester's address, learnt from its datagrams and carried by what a node passes on from it (MsgKind::relay): a node the
// requester never reached can then send it datagrams (the answers to its pulls); a node that passes on what it did not
// have from the requester directly carries nothing
TEST(requester_address_carried)
{
	Loop loop;
	const int pc = free_port(), pd = free_port();
	const RunPlan plan = plan_of({ free_port(), free_port() });	// nodes 0 and 1; coordinator endpoints 2 and 3; requesters 4, 5 and 6
	HostDevice dev(loop, CoreCosts{});
	std::vector<Msg> at0, at1, at4, at5;
	auto into = [](std::vector<Msg> &v) { return [&v](int, Msg &&m) { v.push_back(std::move(m)); }; };
	Endpoint n0(plan, { at_of(plan, 0) }, loop, dev, test_bufs(plan)), n1(plan, { at_of(plan, 1) }, loop, dev, test_bufs(plan));
	Endpoint r4(plan, { Endpoint::At{ 4, lo, pc } }, loop, dev, test_bufs(plan)),
		r5(plan, { Endpoint::At{ 5, lo, pd } }, loop, dev, test_bufs(plan));
	n0.start(into(at0), [] {});
	n1.start(into(at1), [] {});
	r4.start(into(at4), [] {});
	r5.start(into(at5), [] {});
	auto from = [](int src, Msg m) {
		m.h.src = src;
		return m;
	};
	auto passed = [&](int src, int to, const Msg &inner) {	// a MsgKind::relay of src's to node `to`
		Msg w = from(src, make_msg(MsgKind::relay, 0, 0, to, 0));
		w.data = pack_inner(inner);
		return w;
	};
	n1.way_out(1).datagram(4, from(1, numbered(0, 10)));		// node 1 never heard requester 4: lost
	CHECK(n1.counts(1).lost == 1);
	// requester 4's question to node 1 through node 0, which it reaches: node 0 learns where requester 4 is from its
	// datagram, and passes it on (as its own, as the protocol does) with that address
	r4.way_out(4).datagram(0, passed(4, 1, from(4, numbered(1, 10))));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 1; }));
	CHECK(at0[0].h.aux == 0 && relayed_from(at0[0]) == 4);
	n0.way_out(0).datagram(1, from(0, std::move(at0[0])));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 1; }));
	CHECK(relayed_from(at1[0]) == 4 && at1[0].h.aux == pc && at1[0].h.aux2 == ipv4_bits(lo));
	n1.way_out(1).datagram(4, from(1, numbered(2, 10)));
	CHECK(run_until(loop, 2, [&] { return at4.size() == 1; }));
	CHECK(intact(at4[0], 2, 10) && n1.counts(1).lost == 1);
	// the same for requester 5, its message passed on by a node that had it from it directly before
	r5.way_out(5).datagram(0, from(5, numbered(3, 10)));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 2; }));
	n0.way_out(0).datagram(1, from(0, passed(5, 1, from(5, numbered(4, 10)))));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 2; }));
	CHECK(at1[1].h.aux == pd);
	n1.way_out(1).datagram(5, from(1, numbered(5, 10)));
	CHECK(run_until(loop, 2, [&] { return at5.size() == 1; }));
	CHECK(intact(at5[0], 5, 10) && n1.counts(1).lost == 1);
	// requester 6's message, which node 0 never had from it: passed on without an address, node 1 cannot reach it
	n0.way_out(0).datagram(1, from(0, passed(6, 1, from(6, numbered(6, 10)))));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 3; }));
	CHECK(relayed_from(at1[2]) == 6 && at1[2].h.aux == 0);
	n1.way_out(1).datagram(6, from(1, numbered(7, 10)));
	CHECK(n1.counts(1).lost == 2);
}

// Each endpoint at the address the plan gives it (its node and coordinator lines); a requester is not in the plan. A
// node's process hosts both of its device's endpoints in one Endpoint: what one sends the other is handed over in the
// process, nothing sent on the network
TEST(device_endpoints)
{
	Loop loop;
	const int p0 = free_port(), p1 = free_port();
	const RunPlan plan = plan_of({ p0, p1 });		// nodes 0 and 1; coordinator endpoints 2 and 3; requesters from 4
	std::string ip;
	int port = 0;
	CHECK(plan_address(plan, 3, ip, port) && ip == lo && port == plan.addr[3].second && port != p1);
	CHECK(plan_address(plan, 1, ip, port) && port == p1 && !plan_address(plan, 4, ip, port) && !plan_address(plan, -1, ip, port));
	std::vector<std::pair<int, Msg>> got;
	HostDevice dev(loop, CoreCosts{});
	Endpoint d(plan, { at_of(plan, 0), at_of(plan, 2) }, loop, dev, test_bufs(plan));
	d.start([&](int e, Msg &&m) { got.emplace_back(e, std::move(m)); }, [] {});
	Msg a = numbered(1, 10), b = numbered(2, 10);
	a.h.src = 0;
	b.h.src = 2;
	d.way_out(0).datagram(2, std::move(a));
	d.way_out(2).datagram(0, std::move(b));
	CHECK(run_until(loop, 2, [&] { return got.size() == 2; }));
	CHECK(got[0].first == 2 && intact(got[0].second, 1, 10) && got[1].first == 0 && intact(got[1].second, 2, 10));
	CHECK(d.counts(0).out_udp == 0 && d.counts(2).out_udp == 0 && d.counts(0).lost == 0 && d.counts(2).lost == 0);
}
