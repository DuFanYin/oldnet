// requester --plan <file> --id <n >= 2N> --ip <ip> --port <p> --req-id <c> --prompt <file> --n-gen <k>
//                 --out <file> [--timeout <s>]
// One request of a run: the protocol's requester (protocol/requester/requester.h) on a real network. It listens on
// ip:port (UDP), sends the request to every node in the plan, takes the tokens its coordinator hands on and pulls
// those it lacks, and ends when it has the k tokens, writing to <out>:
//   tokens <id>...                    the generated tokens
//   ms <t>...                         when each came, since it sent the request
// What the request's coordinators did (its recomputations, the shards they assigned, the take-overs) is in the logs of the
// nodes whose devices held them (protocol/device/coordinator_roles.h). Exit code 0 when it has them all; 2 if the timeout
// came first, 3 if it was asked to end (SIGINT, SIGTERM, SIGHUP) first (what it had is written either way).
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/clock.h"
#include "protocol/requester/requester.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/process.h"

using namespace device;
using namespace protocol;

namespace runtime {

static void write_out(const std::string &path, const Requester &q)
{
	FILE *f = fopen(path.c_str(), "w");
	if (!f)
		throw std::runtime_error(std::format("cannot write {}", path));
	std::print(f, "tokens");
	for (int32_t t : q.tokens().out())
		std::print(f, " {}", t);
	std::print(f, "\nms");
	for (uint64_t t : q.tokens().came_at())
		std::print(f, " {:.1f}", (t - q.started()) / 1e6);
	std::println(f);
	fclose(f);
}

}	// namespace runtime

using namespace runtime;

int main(int argc, char **argv)
try {
	std::string plan_path, ip, prompt_path, out_path;
	int id = -1, port = 0, n_gen = 0;
	uint32_t request_id = 0;
	double timeout_s = 600;
	for (int i = 1; i + 1 < argc; i += 2) {
		const std::string a = argv[i], v = argv[i + 1];
		if (a == "--plan")
			plan_path = v;
		else if (a == "--id")
			id = atoi(v.c_str());
		else if (a == "--ip")
			ip = v;
		else if (a == "--port")
			port = atoi(v.c_str());
		else if (a == "--req-id")
			request_id = (uint32_t)atoll(v.c_str());
		else if (a == "--prompt")
			prompt_path = v;
		else if (a == "--n-gen")
			n_gen = atoi(v.c_str());
		else if (a == "--out")
			out_path = v;
		else if (a == "--timeout")
			timeout_s = atof(v.c_str());
		else
			throw std::invalid_argument(std::format("requester: unknown option {}", a));
	}
	if (plan_path.empty() || ip.empty() || prompt_path.empty() || out_path.empty() || port <= 0 || n_gen <= 0 || !request_id)
		throw std::invalid_argument("usage: requester --plan <file> --id <n> --ip <ip> --port <p> --req-id <c> --prompt <file> --n-gen <k> "
		    "--out <file> [--timeout <s>]");
	process_setup();
	const RunPlan plan = read_plan(plan_path);
	if (!plan.layout.is_requester(id))
		throw std::invalid_argument(std::format("a requester's id is at least twice the number of nodes, {}", 2 * plan.layout.N));
	device::dilate(plan.log_t0, plan.dilation);	// before the clock is read for the run
	if (plan.log_t0)
		log_since(plan.log_t0);
	std::vector<int32_t> prompt;
	{
		FILE *f = fopen(prompt_path.c_str(), "r");
		if (!f)
			throw std::runtime_error(std::format("cannot read {}", prompt_path));
		int t;
		while (fscanf(f, "%d", &t) == 1)
			prompt.push_back(t);
		fclose(f);
	}
	log_owner(std::format("requester {}: ", id));
	Loop loop;
	HostDevice dev(loop, device::CoreCosts{});	// a device of its own that charges nothing
	const DatagramRoom room = datagram_room(plan.layout, plan.link, plan.set, 0, 0, 0, 0);
	Endpoint net(plan, { Endpoint::At{ id, ip, port } }, loop, dev, udp_buffers(room.in, room.out, plan.dev.sock));
	Uplink up(plan.link);	// the process's link up: the requester's alone
	Requester requester(plan.layout, plan.set, net.way_out(id), up, id, request_id, prompt, n_gen);
	loop.log_slow("", [](const std::string &s) { log_own(s); });
	if (!fits(requester.request(), plan.set.n_ctx))
		throw std::runtime_error(std::format("requester {}: {} prompt tokens and {} to generate do not fit in the nodes' {} positions", id, prompt.size(),
		    n_gen, plan.set.n_ctx));
	net.start([&requester](int, Msg &&m) { requester.message(device_ns(), std::move(m)); },
		  [&requester] { requester.woken(device_ns()); });
	const uint64_t t0 = device_ns();
	requester.start(t0);
	int code = 0;
	loop.on_signal([&](int sig) {
		if (ends_process(sig)) {
			code = 3;
			loop.stop();
		}
	});
	loop.run(requester.tick_ns(), [&] {
		const uint64_t t = device_ns();
		requester.tick(t);
		if (requester.done())
			loop.stop();
		else if (t - t0 > s_ns(timeout_s)) {
			code = 2;
			loop.stop();
		}
	});
	process_ending();
	log_own(net.counts_line(id));
	write_out(out_path, requester);
	return code;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
