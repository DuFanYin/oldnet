// swarm-client --plan <file> --id <n >= N> --ip <ip> --port <p> --conv <c> --prompt <file> --n-gen <k>
//              --out <file> [--timeout <s>]
// One conversation of a run: the protocol core's client (swarm/core/client.h, R7-R10) on a real
// network. It listens on ip:port (TCP and UDP), asks every node in the plan, and ends when it has
// the k tokens, writing to <out>:
//   tokens <id>...                    the generated tokens
//   ms <t>...                         when each came, since the client began
//   startovers <n> assigns <n>        how often it started the conversation over, filled a seat
// Exit code 0 when it has them all; 2 if the timeout came first (what it had is written).
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "model/util.h"
#include "swarm/core/client.h"
#include "swarm/runtime/endpoint.h"

static void write_out(const std::string &path, const Client &c)
{
	FILE *f = fopen(path.c_str(), "w");
	if (!f)
		die("cannot write %s", path.c_str());
	fprintf(f, "tokens");
	for (int32_t t : c.out)
		fprintf(f, " %d", t);
	fprintf(f, "\nms");
	for (uint64_t t : c.tok_t)
		fprintf(f, " %.1f", (t - c.t0) / 1e6);
	fprintf(f, "\nstartovers %zu assigns %llu\n", c.startovers.size(), (unsigned long long)c.assigns);
	fclose(f);
}

int main(int argc, char **argv)
{
	std::string plan_path, ip, prompt_path, out_path;
	int id = -1, port = 0, n_gen = 0;
	uint32_t conv = 0;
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
		else if (a == "--conv")
			conv = (uint32_t)atoll(v.c_str());
		else if (a == "--prompt")
			prompt_path = v;
		else if (a == "--n-gen")
			n_gen = atoi(v.c_str());
		else if (a == "--out")
			out_path = v;
		else if (a == "--timeout")
			timeout_s = atof(v.c_str());
		else
			die("swarm-client: unknown option %s", a.c_str());
	}
	if (plan_path.empty() || ip.empty() || prompt_path.empty() || out_path.empty() || port <= 0 || n_gen <= 0 || !conv)
		die("usage: swarm-client --plan <file> --id <n> --ip <ip> --port <p> --conv <c> --prompt <file> --n-gen <k> "
		    "--out <file> [--timeout <s>]");
	signal(SIGPIPE, SIG_IGN);
	const Plan plan = read_plan(plan_path);
	if (id < plan.lay.N)
		die("a client's id is at least the number of nodes, %d", plan.lay.N);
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
	Client client(plan.lay, net, id, conv, prompt, n_gen);
	cl = &client;
	loop.log_slow("client " + std::to_string(id) + ": ", [&net](const std::string &s) { net.log(s); });
	if (!client.fits())
		die("client %d: %zu prompt tokens and %d to generate do not fit in the nodes' %d positions", id, prompt.size(), n_gen,
		    plan.lay.set.ctx);
	net.start();
	const uint64_t t0 = now_ns();
	client.start(t0);
	int code = 0;
	size_t had = 0;
	loop.run(client.tick_ns(), [&] {
		const uint64_t t = now_ns();
		client.tick(t);
		if (client.out.size() != had) {
			had = client.out.size();
			net.log("client " + std::to_string(id) + ": conversation " + std::to_string(conv) + ": " +
				std::to_string(had) + " of " + std::to_string(n_gen) + " tokens");
		}
		if (client.done())
			loop.stop();
		else if (t - t0 > (uint64_t)(timeout_s * 1e9)) {
			code = 2;
			loop.stop();
		}
	});
	net.log("client " + std::to_string(id) + ": " + net.counts_line());
	write_out(out_path, client);
	fflush(stderr);
	_exit(code);
}
