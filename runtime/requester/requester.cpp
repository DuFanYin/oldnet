// requester --plan <file> --id <n >= N> --ip <ip> --port <p> [--number <c>] --prompt <file> --n-gen <k>
//                 --out <file> [--timeout <s>]
// One request of a run: the protocol's requester (protocol/requester/requester.h) on a real network. It listens on ip:port (UDP),
// tells the coordinator of the request (its name: this requester's id and the number, one it has not used before; by the
// clock if not given, number.h), gives it to the nodes that ask for it, asks for the tokens it lacks, and ends when it
// has the k tokens and every node there knows (or three failure timeouts after it has them), writing to <out>:
//   tokens <id>...                    the generated tokens
//   ms <t>...                         when each came, since it sent the request
// What the request's coordinators did (its recomputations, the shards they wished nodes on, the take-overs) is in the logs
// of the nodes that held the role. Exit code 0 when it has them all; 2 if the timeout
// came first, 3 if it was asked to end (SIGINT, SIGTERM, SIGHUP) first (what it had is written either way).
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/clock.h"
#include "planning/sockets.h"
#include "protocol/requester/requester.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/process.h"
#include "runtime/requester/number.h"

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
	std::optional<uint32_t> number;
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
		else if (a == "--number")
			number = (uint32_t)atoll(v.c_str());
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
	if (plan_path.empty() || ip.empty() || prompt_path.empty() || out_path.empty() || port <= 0 || n_gen <= 0)
		throw std::invalid_argument("usage: requester --plan <file> --id <n> --ip <ip> --port <p> [--number <c>] --prompt <file> "
		    "--n-gen <k> --out <file> [--timeout <s>]");
	process_setup();
	const RunPlan plan = read_plan(plan_path);
	if (!plan.layout.is_requester(id))
		throw std::invalid_argument(std::format("a requester's id is at least the number of nodes, {}", plan.layout.N));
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
	Endpoint net(plan, Endpoint::At{ id, ip, port }, loop, dev, planning::udp_room(plan.net, plan.set, plan.layout.N, plan.dev.sock));
	Requester requester(plan.layout, plan.shape, plan.set, net.way_out(), id, number ? *number : number_by_clock(), prompt, n_gen);
	loop.log_slow("", [](const std::string &s) { log_own(s); });
	if (!fits((int)prompt.size(), plan.set.chunk_len, n_gen, plan.set.n_ctx))
		throw std::runtime_error(std::format("requester {}: {} prompt tokens and {} to generate are none, or do not fit in the nodes' {} positions", id, prompt.size(),
		    n_gen, plan.set.n_ctx));
	net.start([&requester](int from, std::vector<char> &&d) { requester.message(device_ns(), from, std::move(d)); });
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
		if (requester.over() || (requester.done() && t - requester.tokens().came_at().back() > 3 * ms_ns(plan.set.failure_timeout_ms)))
			loop.stop();
		else if (!requester.done() && t - t0 > s_ns(timeout_s)) {
			code = 2;
			loop.stop();
		}
	});
	process_ending();
	log_own(net.counts_line());
	write_out(out_path, requester);
	return code;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
