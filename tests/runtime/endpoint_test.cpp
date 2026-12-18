// Tests of an endpoint and its loop (runtime/endpoint.h, loop.h): the link's pace, the loop's passes, a requester's address, a device's endpoints.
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
#include "base/clock.h"
#include "base/util.h"
#include "gguf.h"
#include "layout/node_budget.h"
#include "model/model.h"
#include "protocol/reduce.h"
#include "protocol/relay.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/fetch.h"
#include "runtime/node/rows.h"
#include "runtime/run_plan.h"

using namespace base;
using namespace model;
using namespace protocol;
using namespace runtime;

// A run with no emulated links (pace_link: endpoint.h): what an endpoint sends goes on its link up one message after
// another at the link's rate, given the kernel as it goes on (RELEASE_EARLY early at most), a message over a
// connection behind the datagrams before it; the datagrams waiting for the link or on it at most the send buffer's
// room (DATAGRAM_CHARGE each), one more lost there; room again once the link has taken them
void test_link_paced()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	RunPlan plan = plan_of({ pa, pb });
	plan.pace_link = true;
	plan.link.mbit = 8;	// 1200 bytes and the header: about 1.26 ms
	const uint64_t each = plan.link.ns(1200);
	std::vector<uint64_t> at;
	std::vector<int> order;
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	Endpoint b(plan, 1, LO, pb, loop, [&](Msg &&m) {
		at.push_back(now_ns());
		order.push_back((int)m.h.req_id);
	});
	a.bufs.out = 4 * DATAGRAM_CHARGE;
	a.start();
	b.start();
	const uint64_t t0 = now_ns();
	for (int k = 0; k < 6; k++)	// the first four fit in the send buffer, the last two are lost
		a.datagram(1, numbered(k, 1200));
	a.send(1, numbered(9, 1200));	// behind the four
	CHECK(a.counts.lost == 2 && a.counts.lost_at_buffer == 2 && a.counts.link_held == 4);
	CHECK(a.counts.link_wait_most_ns > 3 * each && a.counts.link_wait_most_ns <= 4 * each);
	CHECK(run_until(loop, 2, [&] { return at.size() == 5; }));
	CHECK(order == std::vector<int>({ 0, 1, 2, 3, 9 }));
	for (size_t k = 0; k < at.size(); k++)
		CHECK(at[k] + Endpoint::RELEASE_EARLY >= t0 + k * each);
	a.datagram(1, numbered(10, 1200));	// the link has taken them: room again
	CHECK(run_until(loop, 2, [&] { return at.size() == 6; }));
	CHECK(order.back() == 10 && a.counts.lost == 2);
}

// a message to itself comes in the loop's next pass, not inside the call that sends it
void test_to_itself()
{
	Loop loop;
	const int pa = free_port();
	const RunPlan plan = plan_of({ pa });
	std::vector<Msg> got;
	Endpoint a(plan, 0, LO, pa, loop, [&](Msg &&m) { got.push_back(std::move(m)); });
	a.start();
	a.send(0, numbered(5, 10));
	CHECK(got.empty());
	CHECK(run_until(loop, 1, [&] { return got.size() == 1; }));
	CHECK(intact(got[0], 5, 10) && a.connections_out() == 0);
}

// a node's datagrams that wait for its link up (NodeNetwork::wake_at): the call comes at the time asked or a little after,
// in a pass of the loop, which wakes for it between its ticks; each time asked, a call
void test_wake_at()
{
	Loop loop;
	const int pa = free_port();
	const RunPlan plan = plan_of({ pa });
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	a.start();
	std::vector<uint64_t> woken;
	a.on_wake = [&] {
		woken.push_back(now_ns());
		if (woken.size() == 2)
			loop.stop();
	};
	const uint64_t t0 = now_ns();
	a.wake_at(t0 + 60000000);
	a.wake_at(t0 + 20000000);
	loop.run(10000000000ULL, [] {});	// a tick each 10 s: not what wakes it
	CHECK(woken.size() == 2 && woken[0] >= t0 + 20000000 && woken[1] >= t0 + 60000000 && since(t0) < 2);
}

// A requester's address, learnt from its datagrams and carried by what a node passes on from it (K_RELAY): a node the
// requester never reached can then send it datagrams (the answers to its pulls); a node that passes on what it did not
// have from the requester directly carries nothing
void test_requester_address_carried()
{
	Loop loop;
	const int p0 = free_port(), p1 = free_port(), pc = free_port(), pd = free_port();
	const RunPlan plan = plan_of({ p0, p1 });		// nodes 0 and 1; client endpoints 2 and 3; requesters 4, 5 and 6
	std::vector<Msg> at0, at1, at4, at5;
	auto into = [](std::vector<Msg> &v) { return [&v](Msg &&m) { v.push_back(std::move(m)); }; };
	Endpoint n0(plan, 0, LO, p0, loop, into(at0)), n1(plan, 1, LO, p1, loop, into(at1));
	Endpoint r4(plan, 4, LO, pc, loop, into(at4)), r5(plan, 5, LO, pd, loop, into(at5));
	for (Endpoint *e : { &n0, &n1, &r4, &r5 })
		e->start();
	auto from = [](int src, Msg m) {
		m.h.src = src;
		return m;
	};
	auto passed = [&](int src, int to, const Msg &inner) {	// a K_RELAY of src's to node `to`
		Msg w = from(src, make_msg(K_RELAY, 0, 0, to, 0));
		w.data = pack_inner(inner);
		return w;
	};
	n1.datagram(4, from(1, numbered(0, 10)));		// node 1 never heard requester 4: lost
	CHECK(n1.counts.lost == 1);
	// requester 4's question to node 1 through node 0, which it reaches: node 0 learns where requester 4 is from its
	// datagram, and passes it on (as its own, as the protocol does) with that address
	r4.datagram(0, passed(4, 1, from(4, numbered(1, 10))));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 1; }));
	CHECK(at0[0].h.aux == 0 && relayed_from(at0[0]) == 4);
	n0.datagram(1, from(0, std::move(at0[0])));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 1; }));
	CHECK(relayed_from(at1[0]) == 4 && at1[0].h.aux == pc && at1[0].h.aux2 == ipv4_bits(LO));
	n1.datagram(4, from(1, numbered(2, 10)));
	CHECK(run_until(loop, 2, [&] { return at4.size() == 1; }));
	CHECK(intact(at4[0], 2, 10) && n1.counts.lost == 1);
	// the same over a connection, for requester 5
	r5.datagram(0, from(5, numbered(3, 10)));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 2; }));
	n0.send(1, from(0, passed(5, 1, from(5, numbered(4, 10)))));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 2; }));
	CHECK(at1[1].h.aux == pd);
	n1.datagram(5, from(1, numbered(5, 10)));
	CHECK(run_until(loop, 2, [&] { return at5.size() == 1; }));
	CHECK(intact(at5[0], 5, 10) && n1.counts.lost == 1);
	// requester 6's message, which node 0 never had from it: passed on without an address, node 1 cannot reach it
	n0.datagram(1, from(0, passed(6, 1, from(6, numbered(6, 10)))));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 3; }));
	CHECK(relayed_from(at1[2]) == 6 && at1[2].h.aux == 0);
	n1.datagram(6, from(1, numbered(7, 10)));
	CHECK(n1.counts.lost == 2);
}

// A client endpoint is at its device's node's address, its port + CLIENT_PORT_OFFSET; a requester is not in the plan.
// A node's process has both of its device's endpoints: what one sends the other (its sibling) is handed over in the
// process, by datagram or connection alike, nothing sent on the network
void test_device_endpoints()
{
	Loop loop;
	const int p0 = free_port(), p1 = free_port();
	const RunPlan plan = plan_of({ p0, p1 });		// nodes 0 and 1; client endpoints 2 and 3; requesters from 4
	std::string ip;
	int port = 0;
	CHECK(plan_address(plan, 3, ip, port) && ip == LO && port == p1 + CLIENT_PORT_OFFSET);
	CHECK(plan_address(plan, 1, ip, port) && port == p1 && !plan_address(plan, 4, ip, port) && !plan_address(plan, -1, ip, port));
	std::vector<Msg> at0, at2;
	Endpoint n0(plan, 0, LO, p0, loop, [&](Msg &&m) { at0.push_back(std::move(m)); });
	Endpoint c2(plan, 2, LO, p0 + CLIENT_PORT_OFFSET, loop, [&](Msg &&m) { at2.push_back(std::move(m)); });
	n0.sibling = &c2;
	c2.sibling = &n0;
	c2.link_free = n0.link_free;
	Msg a = numbered(1, 10), b = numbered(2, 10);
	a.h.src = 0;
	b.h.src = 2;
	n0.datagram(2, std::move(a));
	c2.send(0, std::move(b));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 1 && at2.size() == 1; }));
	CHECK(intact(at2[0], 1, 10) && intact(at0[0], 2, 10));
	CHECK(n0.counts.out_udp == 0 && c2.counts.out_tcp == 0 && n0.counts.lost == 0 && c2.counts.lost == 0);
}
