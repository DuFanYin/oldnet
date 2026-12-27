// Tests of the plan file (runtime/run_plan.h): the device's lines, the network's, a counts line.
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
#include <thread>
#include <unistd.h>
#include <vector>

#include "common/line.h"
#include "device/clock.h"
#include "gguf.h"
#include "model/model.h"
#include "protocol/base/reduce.h"
#include "runtime/endpoint.h"
#include "runtime/net.h"
#include "runtime/node/budget.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/run_plan.h"
#include "tests/runtime/harness.h"

using namespace model;
using namespace protocol;
using namespace runtime;

// the device's lines: the padding's numbers, its cache (needed with a pad line), its storage
TEST(plan_pad)
{
	const std::string dev = "cache_kib 512\n";
	const std::string pa = plan_with("pad 21.4 21.4 0.4\n" + dev),
			  pb = plan_with("pad 21.4 22.4 0.4\n" + dev + "storage_mbs 20\nstorage_ms 0.5\n");
	const RunPlan a = read_plan(pa), b = read_plan(pb);
	unlink(pa.c_str());
	unlink(pb.c_str());
	CHECK(a.devices.at(0).ops == 21.4 && a.devices.at(0).sw == 21.4 && a.devices.at(0).gbs == 0.4 &&
		a.devices.at(0).cache == 512 * 1024 && !a.devices.at(0).storage.on());
	CHECK(b.devices.at(0).ops == 21.4 && b.devices.at(0).sw == 22.4 && b.devices.at(0).gbs == 0.4 &&
		b.devices.at(0).storage.mbs == 20 && b.devices.at(0).storage.ms == 0.5);
	const uint64_t rows = b.devices.at(0).storage.ns(17, 3328);  // a decode step's rows on shard 0 of 14 x 16
	CHECK(rows + 1 >= 8500000 + 166400 && rows <= 8500000 + 166400);
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4 sleep\n" + dev)));  // the padding's mode, retired
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4 spun\n" + dev)));
	CHECK(plan_refused(plan_with("pad 21.4 21.4\n" + dev)));
	CHECK(plan_refused(plan_with("threads 2\npad 21.4 21.4 0.4\n" + dev)));
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4\n")));                          // no cache
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0\n" + dev)));                      // no bandwidth
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4\n" + dev + "host_gbs 40\n")));  // not a line
	CHECK(plan_refused(plan_with("storage_ms -1\n")));
	CHECK(plan_refused(plan_with("storage_gb -1\n")));
	CHECK(!plan_refused(plan_with("threads 2\n")));
	CHECK(!plan_refused(plan_with("storage_mbs 20\nstorage_ms 0.5\n")));  // storage without padding
	// the device's core, wall ns: with a pad line only
	const std::string pc = plan_with("pad 21.4 21.4 0.4\n" + dev + "core 23926 10536 3080 7500\n");
	const RunPlan k = read_plan(pc);
	unlink(pc.c_str());
	CHECK(k.devices.at(0).core.in == 23926 && k.devices.at(0).core.out == 10536 &&
		k.devices.at(0).core.instruction_ps == 3080 && k.devices.at(0).core.message_instructions == 7500 &&
		k.devices.at(0).core.message_in() == 23926 + 23100 && k.devices.at(0).core.on() &&
		!a.devices.at(0).core.on());
	CHECK(plan_refused(plan_with("core 23926 10536 3080 7500\n")));
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4\n" + dev + "core 23926 10536 3080\n")));
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4\n" + dev + "core 23926 10536 3080 7500 1\n")));
	// the device's socket limits, bytes: both, above 0
	const std::string ps = plan_with("socket_max 4194304 212992\n");
	const RunPlan c = read_plan(ps);
	unlink(ps.c_str());
	CHECK(c.devices.at(0).sock.rmem == 4194304 && c.devices.at(0).sock.wmem == 212992 &&
		c.devices.at(0).sock.said() && !a.devices.at(0).sock.said());
	CHECK(plan_refused(plan_with("socket_max 4194304\n")));
	CHECK(plan_refused(plan_with("socket_max 4194304 0\n")));
	CHECK(plan_refused(plan_with("socket_max 4194304 4194304 4194304\n")));
}

// Nodes of other kinds of device: each kind the nominal device but for its lines, wherever they are; a node of the kind
// its line names. The network's core is the nominal device's, and so is a requester's socket
TEST(plan_devices)
{
	const std::string nominal =
		"pad 21.4 21.4 0.4\ncache_kib 512\ncore 23926 10536 3080 7500\nstorage_mbs 20\nstorage_ms 0.5\nmemory 200\nsocket_max 4194304 4194304\n";
	const std::string pa = plan_with(
		"device slow pad 21.4 21.4 0.2\ndevice card storage_mbs 10\ndevice slow memory 150\n" + nominal,
		{ "", "slow", "card" });
	const RunPlan a = read_plan(pa);
	unlink(pa.c_str());
	CHECK(a.devices.kinds.size() == 3 && a.devices.kind(0) == 0 &&
		a.devices.kinds[(size_t)a.devices.kind(1)].name == "slow" &&
		a.devices.kinds[(size_t)a.devices.kind(2)].name == "card");
	const device::DeviceSpec &every = a.devices.at(0), &slow = a.devices.at(1), &card = a.devices.at(2);
	CHECK(every.gbs == 0.4 && every.memory == 200ull << 20 && every.storage.mbs == 20);
	CHECK(slow.gbs == 0.2 && slow.memory == 150ull << 20 && slow.storage.mbs == 20 && slow.core.in == 23926 &&
		slow.cache == 512 * 1024);
	CHECK(card.gbs == 0.4 && card.memory == 200ull << 20 && card.storage.mbs == 10 && card.storage.ms == 0.5);
	CHECK(a.net.core.in == 23926 && a.devices.nominal().gbs == 0.4 && a.devices.nominal().sock.rmem == 4194304);
	// one kind: the plan's lines as they are, every node of it
	const std::string pb = plan_with(nominal);
	const RunPlan b = read_plan(pb);
	unlink(pb.c_str());
	CHECK(b.devices.kinds.size() == 1 && b.devices.kind_of.empty() && &b.devices.at(0) == &b.devices.kinds[0].spec);
	CHECK(plan_refused(plan_with(nominal, { "slow" })));                    // no line says it
	CHECK(plan_refused(plan_with("device slow\n" + nominal)));              // nothing said of it
	CHECK(plan_refused(plan_with("device slow graph_cap 8\n" + nominal)));  // not a device's line
	CHECK(plan_refused(plan_with("device slow link_up_mbit 8\n" + nominal)));
	CHECK(plan_refused(plan_with("device nominal memory 100\n" + nominal)));    // the nominal's have no name
	CHECK(plan_refused(plan_with("device slow pad 21.4 21.4 0\n" + nominal)));  // (as the nominal's own)
	CHECK(plan_refused(plan_with("device slow storage_ms -1\n" + nominal)));
	CHECK(plan_refused(plan_with("device slow memory 100\n" + nominal, { "slow more" })));
}

// a device's lines (device_lines): the pad is the host's clock over the device's, less the host's own; the core's
// costs do not move with the host's clock (the kernel's are as measured, the protocol's its cycles at the device's
// clock); read back, they are the device's
TEST(device_lines)
{
	const device::DeviceFacts &duo = *device::device_named("duo256m");
	const std::vector<std::string> net = { "link_up_mbit 20", "link_down_mbit 100", "link_delay_ms 20",
		"link_jitter_ms 2", "link_loss 0.001" };
	std::vector<std::string> want = { "pad 20.9504 20.9504 0.5", "cache_kib 2048", "core 23926 10536 3200 0",
		"storage_mbs 20", "storage_ms 0.5", "storage_gb 32", "socket_max 4194304 4194304", "memory 200",
		"graph_cap 16" };
	want.insert(want.end(), net.begin(), net.end());
	CHECK(device_lines(duo, 0, true) == want);
	std::vector<std::string> at45 = want;
	at45[0] = "pad 17 17 0.5";
	CHECK(device_lines(duo, 4.5, true) == at45);
	std::vector<std::string> no_core = want;
	no_core.erase(no_core.begin() + 2);
	CHECK(device_lines(duo, 0, false) == no_core);
	const std::vector<std::string> host = device_lines(*device::device_named("host"), 0, true);
	CHECK(host.size() == 6 + net.size() && host[0] == "storage_mbs 0" && host[2] == "storage_gb 0" &&
		host[4] == "memory 4096" && host[5] == "graph_cap none" && host[3].starts_with("socket_max "));
	CHECK(!device::device_named("pi5"));
	std::string lines;
	for (const std::string &l : want)
		lines += l + "\n";
	const std::string pp = plan_with(lines);
	const RunPlan p = read_plan(pp);
	unlink(pp.c_str());
	const device::DeviceSpec d = device::duo256m();
	CHECK(p.devices.at(0).gbs == d.gbs && p.devices.at(0).cache == d.cache &&
		p.devices.at(0).storage.mbs == d.storage.mbs && p.devices.at(0).storage.ms == d.storage.ms &&
		p.devices.at(0).storage.gb == d.storage.gb && p.devices.at(0).storage.bytes() == 32000000000ull &&
		p.devices.at(0).core.in == d.core.in && p.devices.at(0).core.out == d.core.out &&
		p.devices.at(0).core.instruction_ps == d.core.instruction_ps &&
		p.devices.at(0).core.message_instructions == d.core.message_instructions &&
		p.devices.at(0).memory == 200ull << 20 && p.graph_cap == 16ll << 20 &&
		p.devices.at(0).sock.rmem == 4194304 && p.net.loss == 0.001);
}

// an endpoint's counts on a counts line (device/line.h): each named as the struct names it, in its order, a prefix
// before each; what experiments.run reads
TEST(counts_line)
{
	Endpoint::Counts c;
	c.in_udp = 1;
	c.lost = 9;
	c.lost_at_buffer = 2;
	device::Line l("counts net");
	l.add(c, "x_");
	l.put("y", 3);
	CHECK(l.str() ==
		"counts net x_in_udp=1 x_in_bytes=0 x_out_udp=0 x_out_bytes=0 x_lost=9 x_lost_at_buffer=2 x_in_unknown=0 y=3");
}

// the network's facts: a node's link, a datagram's delay and jitter, the datagrams lost, the plan's lines (absent: the
// network's defaults), not settings; the settings that follow from them (set_from_network), unless a set line says
TEST(plan_network)
{
	const std::string
		pa = plan_with(
			"link_up_mbit 2.5\nlink_down_mbit 7\nlink_delay_ms 5\nlink_jitter_ms 1\nlink_loss 0.01\n"),
		pb = plan_with(""), pc = plan_with("link_delay_ms 5\nset retry_interval_ms 100\n");
	const RunPlan a = read_plan(pa), b = read_plan(pb), c = read_plan(pc);
	unlink(pa.c_str());
	unlink(pb.c_str());
	unlink(pc.c_str());
	CHECK(a.net.up_mbit == 2.5 && a.net.down_mbit == 7 && a.net.delay_ms == 5 && a.net.jitter_ms == 1 &&
		a.net.loss == 0.01);
	CHECK(b.net.up_mbit == 20 && b.net.down_mbit == 100 && b.net.delay_ms == 20 && b.net.jitter_ms == 2 &&
		b.net.loss == 0.001);
	// a value asked again after two of the longest trips and a tick; the link up's rate; the window two round trips
	// of it
	CHECK(a.set.retry_interval_ms == 2 * (5 + 2) + a.set.tick_ms && a.set.up_mbit == 2.5 &&
		protocol::make_timing(a.set).window_bytes(protocol::make_group_config(a.set, {}).link) == 64 * 1024);
	CHECK(b.set.retry_interval_ms == 2 * (20 + 4) + b.set.tick_ms && b.set.up_mbit == 20 &&
		protocol::make_timing(b.set).window_bytes(protocol::make_group_config(b.set, {}).link) == 256 * 1024);
	CHECK(c.set.retry_interval_ms == 100);
	CHECK(plan_refused(plan_with("link_up_mbit 0\n")) && plan_refused(plan_with("link_down_mbit 0\n")));
	CHECK(plan_refused(plan_with("link_mbit 100\n")));
	CHECK(plan_refused(plan_with("datagram_max 1400\n")));  // no longer a line
	CHECK(plan_refused(plan_with("coordinator 0 127.0.0.1 12000\n")));
	CHECK(plan_refused(plan_with("set link_up_mbit 10\n")));
}

// what a plan's budget decides is the plan's to say: the stages whose layers read a table (a line), the model's shape
// on the layout (a line a stage); a plan that says other than its budget takes differs, and the lines the budget gives
// for it make it one that does not
TEST(plan_says_its_budget)
{
	const std::string pa = plan_with(""), pb = plan_with("tables none\n"), pc = plan_with("tables 0\n");
	const RunPlan a = read_plan(pa), none = read_plan(pb), c = read_plan(pc);
	unlink(pa.c_str());
	unlink(pb.c_str());
	unlink(pc.c_str());
	CHECK(a.layout.table_stages == std::vector<int>{ 0 } && none.layout.table_stages.empty() &&
		c.layout.table_stages == std::vector<int>{ 0 });
	CHECK(plan_refused(plan_with("tables 1\n")));  // the layout has one stage
	CHECK(plan_refused(plan_with("tables 0,0\n")) && plan_refused(plan_with("tables x\n")));
	// a stage line: of a stage the layout has, once, its all-reduces' bytes in pairs; with none, a stage of nothing
	CHECK(a.shape == protocol::ModelShape(1));
	CHECK(plan_refused(plan_with("vocab 0\n")) && plan_refused(plan_with("vocab x\n")));
	CHECK(plan_refused(plan_with("stage 1 weights 1 tables 0 history 0 handoff 0 0 handed 0 allreduces\n")));
	CHECK(plan_refused(plan_with("stage 0 weights 1 tables 0 history 0 handoff 0 0 handed 0 allreduces 8\n")) &&
		plan_refused(plan_with("stage 0 weights 1 tables 0 history 0 handoff 0 0 handed 0\n")));
	CHECK(plan_refused(plan_with(
		"stage 0 weights 1 tables 0 history 0 handoff 0 0 handed 0 allreduces\nstage 0 weights 1 tables 0 history 0 handoff 0 0 handed 0 allreduces\n")));

	ModelBudget b;
	b.shape = protocol::ModelShape(1);
	b.n_vocab = 1000;
	b.shape.stages[0] = protocol::ModelShape::StageShape{ { { 4096, 0 }, { 2048, 2048 } }, { 0, 4096 }, 10240, 2,
		5000000, 7000000 };
	CHECK(!plan_differs(a, b).empty());
	const std::vector<std::string> lines = budget_lines(b);
	CHECK(lines ==
		std::vector<std::string>({ "tables none", "vocab 1000",
			"stage 0 weights 5000000 tables 7000000 history 2 handoff 0 4096 handed 10240 allreduces 4096 0 2048 2048" }));
	std::string text;
	for (const std::string &l : lines)
		text += l + "\n";
	const std::string pd = plan_with(text);
	const RunPlan d = read_plan(pd);
	unlink(pd.c_str());
	CHECK(d.layout.table_stages.empty() && d.shape == b.shape);
	CHECK(plan_differs(d, b).empty());
	// a requester's prompt is of the model's tokens, the first to the last; the count not said, any from 0 on
	CHECK(d.has_tokens({ 0, 999 }) && !d.has_tokens({ 0, 1000 }) && !d.has_tokens({ -1 }));
	CHECK(a.has_tokens({ 0, 1000 }) && !a.has_tokens({ -1 }));
	b.table_stages = { 0 };
	CHECK(!plan_differs(d, b).empty());  // the tables' stages alone
	b.table_stages.clear();
	b.n_vocab++;
	CHECK(!plan_differs(d, b).empty());  // ... the model's tokens alone
	b.n_vocab--;
	b.shape.stages[0].allreduces.pop_back();
	CHECK(!plan_differs(d, b).empty());  // ... the model's shape alone
}
