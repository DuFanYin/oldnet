// client --plan <file> --id <n >= N> --ip <ip> --port <p> --req-id <c> --prompt <file> --n-gen <k>
//              --out <file> [--timeout <s>]
// One request of a run: the protocol's client (protocol/client/client.h) on a real network. It listens on ip:port (TCP
// and UDP), polls every node in the plan, and ends when it has the k tokens, writing to <out>:
//   tokens <id>...                    the generated tokens
//   ms <t>...                         when each came, since the client began
//   recomputations <n> assigns <n>    how often it recomputed the request, assigned a shard a node
// Exit code 0 when it has them all; 2 if the timeout came first, 3 if it was asked to end (SIGINT, SIGTERM,
// SIGHUP) first (what it had is written either way).
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "base/clock.h"
#include "base/util.h"
#include "protocol/client/client.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/process.h"

using namespace base;
using namespace protocol;

namespace runtime {

static void write_out(const std::string &path, const Client &c)
{
	FILE *f = fopen(path.c_str(), "w");
	if (!f)
		die("cannot write %s", path.c_str());
	fprintf(f, "tokens");
	for (int32_t t : c.tokens().out())
		fprintf(f, " %d", t);
	fprintf(f, "\nms");
	for (uint64_t t : c.tokens().came_at())
		fprintf(f, " %.1f", (t - c.started()) / 1e6);
	fprintf(f, "\nrecomputations %zu assigns %llu\n", c.counts().recomputations.size(), (unsigned long long)c.counts().assigns);
	fclose(f);
}

}	// namespace runtime

using namespace runtime;

int main(int argc, char **argv)
{
	std::string plan_path, ip, prompt_path, out_path;
	int id = -1, port = 0, n_gen = 0;
	uint32_t req_id = 0;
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
			req_id = (uint32_t)atoll(v.c_str());
		else if (a == "--prompt")
			prompt_path = v;
		else if (a == "--n-gen")
			n_gen = atoi(v.c_str());
		else if (a == "--out")
			out_path = v;
		else if (a == "--timeout")
			timeout_s = atof(v.c_str());
		else
			die("client: unknown option %s", a.c_str());
	}
	if (plan_path.empty() || ip.empty() || prompt_path.empty() || out_path.empty() || port <= 0 || n_gen <= 0 || !req_id)
		die("usage: client --plan <file> --id <n> --ip <ip> --port <p> --req-id <c> --prompt <file> --n-gen <k> "
		    "--out <file> [--timeout <s>]");
	process_setup();
	const RunPlan plan = read_plan(plan_path);
	if (id < plan.lay.N)
		die("a client's id is at least the number of nodes, %d", plan.lay.N);
	base::dilate(plan.log_t0, plan.dilation);	// before the clock is read for the run
	if (plan.log_t0)
		log_since(plan.log_t0);
	std::vector<int32_t> prompt;
	{
		FILE *f = fopen(prompt_path.c_str(), "r");
		if (!f)
			die("cannot read %s", prompt_path.c_str());
		int t;
		while (fscanf(f, "%d", &t) == 1)
			prompt.push_back(t);
		fclose(f);
	}
	Loop loop;
	Client *cl = nullptr;
	Endpoint net(plan, id, ip, port, loop, [&cl](Msg &&m) { cl->message(now_ns(), std::move(m)); });
	Client client(plan.lay, plan.set, net, id, req_id, prompt, n_gen);
	cl = &client;
	loop.log_slow("client " + std::to_string(id) + ": ", [&net](const std::string &s) { net.log(s); });
	if (!client.fits())
		die("client %d: %zu prompt tokens and %d to generate do not fit in the nodes' %d positions", id, prompt.size(), n_gen,
		    plan.set.n_ctx);
	net.start();
	const uint64_t t0 = now_ns();
	client.start(t0);
	int code = 0;
	size_t had = 0;
	uint64_t t_done = 0;	// with every token it says so (POLL_DONE), and goes once every node there has answered (at most 2.5 periods)
	loop.on_signal([&](int sig) {
		if (ends_process(sig)) {
			code = 3;
			loop.stop();
		}
	});
	loop.run(client.tick_ns(), [&] {
		const uint64_t t = now_ns();
		client.tick(t);
		if (client.tokens().out().size() != had) {
			had = client.tokens().out().size();
			net.log("client " + std::to_string(id) + ": request " + std::to_string(req_id) + ": " +
				std::to_string(had) + " of " + std::to_string(n_gen) + " tokens");
		}
		if (client.done()) {
			if (!t_done)
				t_done = t;
			if (client.told_done() || t - t_done > 2 * ms_ns(plan.set.poll_ms) + ms_ns(plan.set.poll_ms) / 2)
				loop.stop();
		} else if (t - t0 > s_ns(timeout_s)) {
			code = 2;
			loop.stop();
		}
	});
	process_ending();
	net.log("client " + std::to_string(id) + ": " + net.counts_line());
	write_out(out_path, client);
	return code;
}
