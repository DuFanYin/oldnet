// requester --plan <file> --id <n >= N> --ip <ip> --port <p> --prompt <file> --n-gen <k> --out <file> [--timeout <s>]
// One request of a run: the protocol's requester (protocol/requester/requester.h) on a real network. It listens on
// ip:port (UDP), tells nodes of the request, gives it to those that ask for it, asks for the tokens it lacks, and ends
// when it has the k tokens and enough nodes have written that (or three failure timeouts after it has them), writing to
// <out>:
//   tokens <id>...                    the generated tokens
// When it started to ask and when each token came are its events (request, token, done: below).
// The numbers it used before, in processes there were, it takes to be below the clock's (number.h). Exit code 0 when it
// has them all; 1 if the nodes know of a later request of its own; 2 if the timeout came first, 3 if it was asked to
// end (SIGINT, SIGTERM, SIGHUP) first (what it had is written in each case).
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "device/clock.h"
#include "device/line.h"
#include "planning/sockets.h"
#include "protocol/optimize/kept_asks.h"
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
	for (int32_t t : q.tokens().tokens)
		std::print(f, " {}", t);
	std::println(f);
	fclose(f);
}

}  // namespace runtime

using namespace runtime;

int main(int argc, char **argv)
try {
	std::string plan_path, ip, prompt_path, out_path;
	int id = -1, port = 0, n_gen = 0;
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
		throw std::invalid_argument(
			"usage: requester --plan <file> --id <n> --ip <ip> --port <p> --prompt <file> "
			"--n-gen <k> --out <file> [--timeout <s>]");
	process_setup();
	const RunPlan plan = read_plan(plan_path);
	if (!plan.layout.is_requester(id))
		throw std::invalid_argument(
			std::format("a requester's id is at least the number of nodes, {}", plan.layout.N));
	device::dilate(plan.log_t0, plan.dilation);  // before the clock is read for the run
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
	// a request the nodes would not take, or could not compute, is not asked
	if (!request_fits((int)prompt.size(), plan.set.chunk_len, n_gen, plan.set.n_ctx))
		throw std::runtime_error(std::format(
			"requester {}: {} prompt tokens and {} to generate are none, or do not fit in the nodes' {} positions",
			id, prompt.size(), n_gen, plan.set.n_ctx));
	if (!plan.has_tokens(prompt))
		throw std::runtime_error(std::format(
			"requester {}: a token of the prompt is not one of the model's {}", id, plan.n_vocab));
	log_owner(std::format("requester {}: ", id));
	Loop loop;
	HostDevice dev(loop, device::CoreCosts{});  // a device of its own that charges nothing
	Endpoint net(plan, Endpoint::At{ id, ip, port }, loop, dev,
		planning::udp_room(plan.net, plan.set, plan.layout, plan.devices.nominal().sock));
	Requester requester(plan.layout, plan.shape, plan.set, net.way_out(), id, prompt, n_gen);
	if (plan.set.kept_asks)
		requester.set_producer_forecast(will_produce_token);
	loop.log_slow("", [](const std::string &s) { log_own(s); });
	// each token as it comes is an event (token: requester, request, n: it has its n-th of the request of that
	// number), and the last one more (done: requester, request, tokens)
	net.start([&requester, id, n_gen](int from, std::vector<char> &&bytes) {
		const size_t had = requester.tokens().tokens.size();
		requester.receive_datagram(device_ns(), from, std::move(bytes));
		const size_t has = requester.tokens().tokens.size();
		for (size_t k = had; k < has; k++)
			log_own(device::Line("token")
					.put("requester", id)
					.put("request", requester.request_id.number)
					.put("n", k + 1)
					.str());
		if (had < (size_t)n_gen && has >= (size_t)n_gen)
			log_own(device::Line("done")
					.put("requester", id)
					.put("request", requester.request_id.number)
					.put("tokens", has)
					.str());
	});
	const uint32_t used = number_by_clock();
	const uint64_t t0 = device_ns();
	requester.start(t0, used);
	// an event: it starts to ask its request, of so many tokens, its prompt of so many
	log_own(device::Line("request").put("requester", id).put("tokens", n_gen).put("prompt", prompt.size()).str());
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
		if (requester.is_finished() ||
			(requester.has_all_tokens() &&
				t - requester.tokens().arrived_at.back() > 3 * ms_to_ns(plan.set.failure_timeout_ms)))
			loop.stop();
		else if (requester.is_superseded()) {
			log_own(std::format(
				"the nodes know of a later request of requester {}: its clock was set back", id));
			code = 1;
			loop.stop();
		} else if (!requester.has_all_tokens() && t - t0 > s_to_ns(timeout_s)) {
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
