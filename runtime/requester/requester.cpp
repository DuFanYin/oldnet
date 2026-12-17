// requester --plan <file> --id <n >= 2N> --ip <ip> --port <p> --req-id <c> --prompt <file> --n-gen <k>
//                 --out <file> [--timeout <s>]
// One request of a run: the protocol's requester (protocol/requester/requester.h) on a real network. It listens on
// ip:port (TCP and UDP), sends the request to every node in the plan, takes the tokens its client hands on and pulls
// those it lacks, and ends when it has the k tokens, writing to <out>:
//   tokens <id>...                    the generated tokens
//   ms <t>...                         when each came, since it sent the request
// What the request's clients did (its recomputations, the shards they assigned, the take-overs) is in the logs of the
// nodes whose devices held them (protocol/device/client_roles.h). Exit code 0 when it has them all; 2 if the timeout
// came first, 3 if it was asked to end (SIGINT, SIGTERM, SIGHUP) first (what it had is written either way).
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "base/clock.h"
#include "base/util.h"
#include "protocol/requester/requester.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/process.h"

using namespace base;
using namespace protocol;

namespace runtime {

static void write_out(const std::string &path, const Requester &q)
{
	FILE *f = fopen(path.c_str(), "w");
	if (!f)
		die("cannot write %s", path.c_str());
	fprintf(f, "tokens");
	for (int32_t t : q.tokens().out())
		fprintf(f, " %d", t);
	fprintf(f, "\nms");
	for (uint64_t t : q.tokens().came_at())
		fprintf(f, " %.1f", (t - q.started()) / 1e6);
	fprintf(f, "\n");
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
			die("requester: unknown option %s", a.c_str());
	}
	if (plan_path.empty() || ip.empty() || prompt_path.empty() || out_path.empty() || port <= 0 || n_gen <= 0 || !req_id)
		die("usage: requester --plan <file> --id <n> --ip <ip> --port <p> --req-id <c> --prompt <file> --n-gen <k> "
		    "--out <file> [--timeout <s>]");
	process_setup();
	const RunPlan plan = read_plan(plan_path);
	if (!plan.lay.is_requester(id))
		die("a requester's id is at least twice the number of nodes, %d", 2 * plan.lay.N);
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
	Requester *rq = nullptr;
	Endpoint net(plan, id, ip, port, loop, [&rq](Msg &&m) { rq->message(now_ns(), std::move(m)); });
	Requester requester(plan.lay, plan.set, net, id, req_id, prompt, n_gen);
	rq = &requester;
	loop.log_slow("requester " + std::to_string(id) + ": ", [&net](const std::string &s) { net.log(s); });
	if (!requester.fits())
		die("requester %d: %zu prompt tokens and %d to generate do not fit in the nodes' %d positions", id, prompt.size(),
		    n_gen, plan.set.n_ctx);
	net.start();
	const uint64_t t0 = now_ns();
	requester.start(t0);
	int code = 0;
	loop.on_signal([&](int sig) {
		if (ends_process(sig)) {
			code = 3;
			loop.stop();
		}
	});
	loop.run(requester.tick_ns(), [&] {
		const uint64_t t = now_ns();
		requester.tick(t);
		if (requester.done())
			loop.stop();
		else if (t - t0 > s_ns(timeout_s)) {
			code = 2;
			loop.stop();
		}
	});
	process_ending();
	net.log("requester " + std::to_string(id) + ": " + net.counts_line());
	write_out(out_path, requester);
	return code;
}
