// requester --plan <file> --id <n >= N> --ip <ip> --port <p> --prompt <file> --n-gen <k> --out <file> [--timeout <s>]
//
// One request of a run: the protocol's requester (protocol/requester/requester.h) on a network (udp_network.h), at UDP
// address ip:port. It ends when it has the k tokens and enough nodes have written that it has them, or three failure
// timeouts after it has them. It then writes what it has to <out>:
//   tokens <id>...
// It logs an event as it starts to ask, as each token comes, and as it has them all.
//
// The numbers that earlier processes of this requester used are taken to be below the clock's (number.h).
//
// Exit status: 0 if it has all the tokens. 1 if the nodes know of a later request of its own, or on an error. 2 if the
// timeout came first. 3 if it was asked to end first (SIGINT, SIGTERM, SIGHUP).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/line.h"
#include "device/clock.h"
#include "planning/sockets.h"
#include "protocol/optimize/kept_asks.h"
#include "protocol/requester/requester.h"
#include "runtime/input_gate.h"
#include "runtime/log.h"
#include "runtime/loop.h"
#include "runtime/process.h"
#include "runtime/requester/number.h"
#include "runtime/run_plan.h"
#include "runtime/udp_network.h"

using namespace device;
using namespace protocol;

namespace runtime {

static std::vector<int32_t> read_prompt(const std::string &path)
{
	FILE *file = fopen(path.c_str(), "r");
	if (!file)
		throw std::runtime_error(std::format("cannot read {}", path));
	std::vector<int32_t> tokens;
	for (int token; fscanf(file, "%d", &token) == 1;)
		tokens.push_back(token);
	fclose(file);
	return tokens;
}

static void write_tokens(const std::string &path, const std::vector<int32_t> &tokens)
{
	FILE *file = fopen(path.c_str(), "w");
	if (!file)
		throw std::runtime_error(std::format("cannot write {}", path));
	std::print(file, "tokens");
	for (const int32_t token : tokens)
		std::print(file, " {}", token);
	std::println(file);
	fclose(file);
}

}  // namespace runtime

using namespace runtime;

int main(int argc, char **argv)
try {
	std::string plan_path, ip, prompt_path, out_path;
	int id = -1, port = 0, n_gen = 0;
	double timeout_s = 600;
	for (int i = 1; i + 1 < argc; i += 2) {
		const std::string option = argv[i], value = argv[i + 1];
		if (option == "--plan")
			plan_path = value;
		else if (option == "--id")
			id = atoi(value.c_str());
		else if (option == "--ip")
			ip = value;
		else if (option == "--port")
			port = atoi(value.c_str());
		else if (option == "--prompt")
			prompt_path = value;
		else if (option == "--n-gen")
			n_gen = atoi(value.c_str());
		else if (option == "--out")
			out_path = value;
		else if (option == "--timeout")
			timeout_s = atof(value.c_str());
		else
			throw std::invalid_argument(std::format("requester: unknown option {}", option));
	}
	if (plan_path.empty() || ip.empty() || prompt_path.empty() || out_path.empty() || port <= 0 || n_gen <= 0)
		throw std::invalid_argument(
			"usage: requester --plan <file> --id <n> --ip <ip> --port <p> --prompt <file> "
			"--n-gen <k> --out <file> [--timeout <s>]");
	set_up_signals();
	const RunPlan plan = read_plan(plan_path);
	if (!plan.layout.is_requester(id))
		throw std::invalid_argument(
			std::format("a requester's id is at least the number of nodes, {}", plan.layout.N));
	device::dilate(plan.log_t0, plan.dilation);  // before the clock is read for the run
	if (plan.log_t0)
		set_log_origin(plan.log_t0);
	const std::vector<int32_t> prompt = read_prompt(prompt_path);
	// A request that the nodes would not take, or could not compute, is not asked.
	if (!request_fits((int)prompt.size(), plan.settings.chunk_len, n_gen, plan.settings.n_ctx))
		throw std::runtime_error(std::format(
			"requester {}: {} prompt tokens and {} to generate are none, or do not fit in the nodes' {} positions",
			id, prompt.size(), n_gen, plan.settings.n_ctx));
	if (!plan.has_tokens(prompt))
		throw std::runtime_error(std::format(
			"requester {}: a token of the prompt is not one of the model's {}", id, plan.n_vocab));
	set_log_owner(std::format("requester {}: ", id));
	Loop loop;
	InputGate gate(loop);
	UdpNetwork network(plan, id, EndpointAddress{ ip, port }, loop, gate,
		planning::udp_room(plan.network, plan.settings, plan.layout, plan.devices.nominal().socket_limits));
	Requester requester(plan.layout, plan.shape, plan.settings, network, id, prompt, n_gen);
	if (plan.settings.kept_asks)
		requester.set_producer_forecast(will_produce_token);
	// Each token is an event as it comes: token (requester, request, n), its n-th of the request of that number.
	// The last one is one more: done (requester, request, tokens).
	network.start([&requester, id, n_gen](int sender, std::vector<char> &&bytes) {
		const size_t before = requester.tokens().tokens.size();
		requester.receive_datagram(device_ns(), sender, std::move(bytes));
		const size_t after = requester.tokens().tokens.size();
		for (size_t n = before + 1; n <= after; n++)
			log_own(common::Line("token")
					.put("requester", id)
					.put("request", requester.request_id.number)
					.put("n", n)
					.str());
		if (before < (size_t)n_gen && after >= (size_t)n_gen)
			log_own(common::Line("done")
					.put("requester", id)
					.put("request", requester.request_id.number)
					.put("tokens", after)
					.str());
	});
	const uint32_t last_used_number = number_by_clock();
	const uint64_t started_at = device_ns();
	requester.start(started_at, last_used_number);
	// An event: it starts to ask its request, for so many tokens, with a prompt of so many.
	log_own(common::Line("request").put("requester", id).put("tokens", n_gen).put("prompt", prompt.size()).str());
	int exit_code = 0;
	loop.on_signal([&](int signal) {
		if (is_end_signal(signal)) {
			exit_code = 3;
			loop.stop();
		}
	});
	loop.run(requester.tick_interval(), [&] {
		const uint64_t now = device_ns();
		requester.tick(now);
		if (requester.is_finished() ||
			(requester.has_all_tokens() &&
				now - requester.tokens().arrived_at.back() >
					3 * ms_to_ns(plan.settings.failure_timeout_ms)))
			loop.stop();
		else if (requester.is_superseded()) {
			log_own(std::format(
				"the nodes know of a later request of requester {}: its clock was set back", id));
			exit_code = 1;
			loop.stop();
		} else if (!requester.has_all_tokens() && now - started_at > s_to_ns(timeout_s)) {
			exit_code = 2;
			loop.stop();
		}
	});
	release_signals();
	log_own(network.counts_line());
	write_tokens(out_path, requester.tokens().tokens);
	return exit_code;
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
