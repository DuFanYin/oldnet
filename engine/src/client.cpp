// swarm-client: sends requests to node 0 of a pipeline and records when every token arrives.
//
// usage: swarm-client --node <ip:port> --requests <file> [--n-gen 64] [--concurrency 1] [--out <results file>]
//   requests: one prompt per line, as token ids
//   results: one line per request: "<seq> <sent ns> <n tokens>" then "<token>:<arrival ns>" pairs,
//   times on CLOCK_MONOTONIC (engine/analyze.py reads them; engine/run.py checks the tokens)
// Up to `concurrency` requests are in flight; when one ends the next is sent. After the last,
// the client tells the pipeline to shut down.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "net.h"
#include "util.h"

struct Req {
	std::vector<int32_t> prompt;
	uint64_t sent = 0;
	std::vector<int32_t> toks;
	std::vector<uint64_t> at;
};

static std::vector<int32_t> ids_of(char *line)
{
	std::vector<int32_t> v;
	for (char *p = strtok(line, " \t\n"); p; p = strtok(nullptr, " \t\n"))
		v.push_back(atoi(p));
	return v;
}

int main(int argc, char **argv)
{
	std::string node, reqfile, outfile;
	int n_gen = 64, conc = 1;
	for (int i = 1; i + 1 < argc; i += 2) {
		std::string a = argv[i];
		if (a == "--node") node = argv[i + 1];
		else if (a == "--requests") reqfile = argv[i + 1];
		else if (a == "--n-gen") n_gen = atoi(argv[i + 1]);
		else if (a == "--concurrency") conc = atoi(argv[i + 1]);
		else if (a == "--out") outfile = argv[i + 1];
		else die("unknown option %s", a.c_str());
	}
	size_t colon = node.rfind(':');
	if (colon == std::string::npos || reqfile.empty() || n_gen <= 0 || conc <= 0)
		die("usage: swarm-client --node ip:port --requests file [--n-gen N] [--concurrency S] [--out f]");

	std::vector<Req> reqs;
	FILE *f = fopen(reqfile.c_str(), "r");
	if (!f)
		die("cannot read %s", reqfile.c_str());
	char *line = nullptr;		// a long prompt's line is long: getline grows the buffer
	size_t cap = 0;
	while (getline(&line, &cap, f) > 0) {
		std::vector<int32_t> p = ids_of(line);
		if (!p.empty())
			reqs.push_back(Req{ p, 0, {}, {} });
	}
	free(line);
	fclose(f);
	if (reqs.empty())
		die("%s has no requests", reqfile.c_str());

	int fd = connect_to(node.substr(0, colon), atoi(node.c_str() + colon + 1), 600000);
	Sender out;
	out.start(fd, nullptr);
	out.send(make_msg(MSG_HELLO, 0, ROLE_CLIENT, 0, 0));
	size_t next = 0, finished = 0;
	auto send_next = [&]() {
		Req &r = reqs[next];
		Msg m = make_msg(MSG_REQUEST, next + 1, n_gen, 0, r.prompt.size());
		m.data.resize(r.prompt.size() * sizeof(int32_t));
		memcpy(m.data.data(), r.prompt.data(), m.data.size());
		r.sent = now_ns();
		out.send(std::move(m));
		next++;
	};
	while (next < reqs.size() && next < (size_t)conc)
		send_next();
	while (finished < reqs.size()) {
		Msg m;
		if (!read_msg(fd, m))
			die("node 0 closed the connection");
		uint64_t t = now_ns();
		if (m.h.type != MSG_OUTPUT || m.h.seq < 1 || m.h.seq > reqs.size())
			die("unexpected message type %u for request %u", m.h.type, m.h.seq);
		Req &r = reqs[m.h.seq - 1];
		int32_t tok;
		memcpy(&tok, m.data.data(), sizeof(tok));
		r.toks.push_back(tok);
		r.at.push_back(t);
		if (m.h.T == 1) {
			finished++;
			if (next < reqs.size())
				send_next();
		}
	}
	out.send(make_msg(MSG_SHUTDOWN, 0, 0, 0, 0));
	out.stop();

	if (!outfile.empty()) {
		FILE *o = fopen(outfile.c_str(), "w");
		if (!o)
			die("cannot write %s", outfile.c_str());
		for (size_t i = 0; i < reqs.size(); i++) {
			fprintf(o, "%zu %llu %zu", i + 1, (unsigned long long)reqs[i].sent, reqs[i].toks.size());
			for (size_t k = 0; k < reqs[i].toks.size(); k++)
				fprintf(o, " %d:%llu", reqs[i].toks[k], (unsigned long long)reqs[i].at[k]);
			fprintf(o, "\n");
		}
		fclose(o);
	}
	double ttft = 0, tpot = 0;
	for (const Req &r : reqs) {
		ttft += (r.at[0] - r.sent) / 1e6;
		if (r.at.size() > 1)
			tpot += (r.at.back() - r.at[0]) / 1e6 / (r.at.size() - 1);
	}
	printf("%zu requests, %d tokens each, concurrency %d: first token %.1f ms, then %.2f ms per token (wall, mean)\n",
	       reqs.size(), n_gen, conc, ttft / reqs.size(), tpot / reqs.size());
	return 0;
}
