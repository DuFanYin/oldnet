// Tests of an endpoint and its loop (runtime/endpoint.h, loop.h): who a datagram came from, a requester's address, the
// plan's addresses.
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

#include "device/clock.h"
#include "gguf.h"
#include "model/model.h"
#include "protocol/base/reduce.h"
#include "protocol/transport/datagram.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/budget.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/requester/number.h"
#include "runtime/run_plan.h"
#include "tests/runtime/harness.h"

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

// A node's datagram to another: it comes whole, from the node at the address it came from; to itself, it is lost, never
// sent
TEST(between_nodes)
{
	Loop loop;
	const RunPlan plan = plan_of({ free_port(), free_port() });
	HostDevice dev(loop, CoreCosts{});
	std::vector<std::pair<int, std::vector<char>>> at0, at1;
	Endpoint n0(plan, at_of(plan, 0), loop, dev, test_bufs(plan)),
		n1(plan, at_of(plan, 1), loop, dev, test_bufs(plan));
	n0.start([&](int from, std::vector<char> &&bytes) { at0.emplace_back(from, std::move(bytes)); });
	n1.start([&](int from, std::vector<char> &&bytes) { at1.emplace_back(from, std::move(bytes)); });
	n0.way_out().send(1, numbered(1, 100));
	n1.way_out().send(0, numbered(2, max_datagram));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 1 && at1.size() == 1; }));
	CHECK(at1[0].first == 0 && intact(at1[0].second, 1, 100) && at0[0].first == 1 &&
		intact(at0[0].second, 2, max_datagram));
	CHECK(n0.counts().out_udp == 1 && n0.counts().in_udp == 1 && n0.counts().out_bytes == 100 &&
		n0.counts().in_bytes == max_datagram);
	n0.way_out().send(0, numbered(3, 10));                // to itself
	n0.way_out().send(1, numbered(4, max_datagram + 1));  // larger than a datagram of the protocol
	CHECK(n0.counts().lost == 2 && n0.counts().out_udp == 1);
}

// A requester's address, learnt from its datagrams: a node the requester never reached cannot send it any (lost); once
// it heard the requester, it can. A requester started again on another port is learnt again, and another requester at a
// port one was at is itself. A datagram from an address that is no node's, not the protocol's of a requester, is
// dropped
TEST(requester_address)
{
	Loop loop;
	const int pc = free_port(), pd = free_port();
	const RunPlan plan = plan_of({ free_port() });  // node 0; requesters from 1
	HostDevice dev(loop, CoreCosts{});
	std::vector<std::pair<int, std::vector<char>>> at0, at1;
	auto into = [](std::vector<std::pair<int, std::vector<char>>> &v) {
		return [&v](int from, std::vector<char> &&bytes) { v.emplace_back(from, std::move(bytes)); };
	};
	auto of_requester = [&plan](int id) {  // the protocol's datagram, from requester id
		Datagram d;
		d.sender = id;
		return encode(
			d, make_group_id(plan.layout, make_group_config(plan.set, plan.shape), make_timing(plan.set)));
	};
	Endpoint n0(plan, at_of(plan, 0), loop, dev, test_bufs(plan));
	n0.start(into(at0));
	{
		Endpoint r1(plan, Endpoint::At{ 1, lo, pc }, loop, dev, test_bufs(plan));
		r1.start(into(at1));
		n0.way_out().send(1, numbered(0, 10));  // node 0 never heard requester 1: lost
		CHECK(n0.counts().lost == 1);
		r1.way_out().send(0, numbered(1, 10));  // not the protocol's datagram: of no endpoint known
		r1.way_out().send(0, of_requester(1));
		CHECK(run_until(loop, 2, [&] { return at0.size() == 1; }));
		CHECK(at0[0].first == 1 && n0.counts().in_unknown == 1);
		n0.way_out().send(1, numbered(2, 10));
		CHECK(run_until(loop, 2, [&] { return at1.size() == 1; }));
		CHECK(at1[0].first == 0 && intact(at1[0].second, 2, 10) && n0.counts().lost == 1);
	}
	{  // requester 2 where requester 1 was
		Endpoint r2(plan, Endpoint::At{ 2, lo, pc }, loop, dev, test_bufs(plan));
		std::vector<std::pair<int, std::vector<char>>> at2;
		r2.start(into(at2));
		r2.way_out().send(0, of_requester(2));
		CHECK(run_until(loop, 2, [&] { return at0.size() == 2; }));
		CHECK(at0[1].first == 2);
		n0.way_out().send(2, numbered(3, 10));
		CHECK(run_until(loop, 2, [&] { return at2.size() == 1; }));
		CHECK(intact(at2[0].second, 3, 10));
	}
	// requester 1 again, at another port: learnt there
	Endpoint r1(plan, Endpoint::At{ 1, lo, pd }, loop, dev, test_bufs(plan));
	at1.clear();
	r1.start(into(at1));
	r1.way_out().send(0, of_requester(1));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 3; }));
	n0.way_out().send(1, numbered(4, 10));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 1; }));
	CHECK(at0[2].first == 1 && intact(at1[0].second, 4, 10));
}

// A request's number by the clock: a later one each time it is taken, by whatever process
TEST(number_by_the_clock)
{
	const uint32_t a = number_by_clock(), b = number_by_clock();
	CHECK(b - a >= 1 && b - a < 1000);
}

// Each node at the address the plan gives it (its node line); a requester is not in the plan
TEST(plan_addresses)
{
	const int p0 = free_port(), p1 = free_port();
	const RunPlan plan = plan_of({ p0, p1 });  // nodes 0 and 1; requesters from 2
	std::string ip;
	int port = 0;
	CHECK(plan_address(plan, 0, ip, port) && ip == lo && port == p0);
	CHECK(plan_address(plan, 1, ip, port) && port == p1 && !plan_address(plan, 2, ip, port) &&
		!plan_address(plan, -1, ip, port));
}
