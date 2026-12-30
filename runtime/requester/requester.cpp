// requester --plan <file> --id <n >= N> --ip <ip> --port <p> --prompt <file> --n-gen <k> [--timeout <s>]
//
// One request of a run: the protocol's requester (protocol/requester/requester.h) on a network (udp_network.h), at UDP
// address ip:port. It ends when it has the k tokens and enough nodes have written that it has them, or three failure
// timeouts after it has them. It logs an event as it starts to ask, as each token comes, with the token, and as it
// has them all: its answer is these events, and it writes no other file.
//
// The numbers that earlier processes of this requester used are taken to be below the clock's (number.h).
//
// Exit status: 0 if it has all the tokens. 1 if the nodes know of a later request of its own, or on an error. 2 if the
// timeout came first. 3 if it was asked to end first (SIGINT, SIGTERM, SIGHUP).
#include <cstdint>
#include <cstdio>
#include <format>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "common/line.h"
#include "common/numbers.h"
#include "common/options.h"
#include "device/clock.h"
#include "planning/sockets.h"
#include "protocol/optimize/kept_asks.h"
#include "protocol/requester/requester.h"
#include "runtime/input_gate.h"
#include "runtime/log.h"
#include "runtime/loop.h"
#include "runtime/process.h"
#include "runtime/requester/number.h"
#include "runtime/requester/token_files.h"
#include "runtime/run_plan.h"
#include "runtime/udp_network.h"

using namespace device;
using namespace protocol;

namespace runtime {

namespace {

// The program. Returns its exit status.
int run_requester(int argc, char **argv)
{
	const common::Options options(
		argc, argv, { "--plan", "--id", "--ip", "--port", "--prompt", "--n-gen", "--timeout" });
	const std::string plan_path = options.text("--plan"), ip = options.text("--ip");
	const std::string prompt_path = options.text("--prompt");
	const int id = options.number("--id", -1);
	const uint16_t port = options.number("--port", uint16_t{ 0 });
	const int n_gen = options.number("--n-gen", 0);
	const double timeout_s = options.number("--timeout", 600.0);
	if (plan_path.empty() || ip.empty() || prompt_path.empty() || port == 0 || n_gen <= 0)
		throw std::invalid_argument(
			"usage: requester --plan <file> --id <n> --ip <ip> --port <p> --prompt <file> "
			"--n-gen <k> [--timeout <s>]");
	set_up_signals();
	const RunPlan plan = read_plan(plan_path);
	if (!plan.layout.is_requester(id))
		throw std::invalid_argument(
			std::format("a requester's id is at least the number of nodes, {}", plan.layout.N));
	device::set_run_clock(plan.log_t0, plan.dilation);  // before the clock is read for the run
	if (plan.log_t0)
		set_log_origin(plan.log_t0);
	const std::vector<int32_t> prompt = read_prompt(prompt_path);
	// A request that the nodes would not take, or could not compute, is not asked.
	if (!request_fits(common::narrow<int>(prompt.size()), plan.settings.chunk_len, n_gen, plan.settings.n_ctx))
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
	// An event as each token comes: token (requester, request, n, value), its n-th of that request. With the last
	// comes one more: done (requester, request, tokens).
	network.start([&requester, id, n_gen](DatagramInput &&datagram) {
		const common::IndexedVector<int32_t> &tokens = requester.tokens().tokens;
		const int before = tokens.size();
		requester.receive_datagram(
			common::Time::from_ns(device_ns()), datagram.sender, std::move(datagram.bytes));
		const int after = tokens.size();
		for (int n = before + 1; n <= after; n++)
			log_own(common::Line("token")
					.put("requester", id)
					.put("request", requester.request_id().number)
					.put("n", n)
					.put("value", tokens[n - 1])
					.str());
		if (before < n_gen && after >= n_gen)
			log_own(common::Line("done")
					.put("requester", id)
					.put("request", requester.request_id().number)
					.put("tokens", after)
					.str());
	});
	const uint32_t last_used_number = wait_for_clock_number();
	const uint64_t started_at = device_ns();
	requester.start(common::Time::from_ns(started_at), last_used_number);
	// An event: it starts to ask its request, for so many tokens, with a prompt of so many. (The request has no
	// number yet: the requester takes one above those the nodes tell it were used.)
	log_own(common::Line("request").put("requester", id).put("tokens", n_gen).put("prompt", prompt.size()).str());
	int exit_code = 0;
	loop.on_signal([&](int signal) {
		if (is_end_signal(signal)) {
			exit_code = 3;
			loop.stop();
		}
	});
	loop.run(requester.tick_interval().ns(), [&] {
		const uint64_t now = device_ns();
		requester.tick(common::Time::from_ns(now));
		if (requester.is_finished() ||
			(requester.has_all_tokens() &&
				now - requester.tokens().arrived_at.back().ns() >
					3 * common::ms_to_ns(plan.settings.failure_timeout_ms)))
			loop.stop();
		else if (requester.is_superseded()) {
			log_own(std::format(
				"the nodes know of a later request of requester {}: its clock was set back", id));
			exit_code = 1;
			loop.stop();
		} else if (!requester.has_all_tokens() && now - started_at > common::s_to_ns(timeout_s)) {
			exit_code = 2;
			loop.stop();
		}
	});
	release_signals();
	log_own(network.counts_line());
	return exit_code;
}

}  // namespace

}  // namespace runtime

int main(int argc, char **argv)
try {
	return runtime::run_requester(argc, argv);
} catch (const std::exception &e) {
	std::println(stderr, "{}", e.what());
	return 1;
}
