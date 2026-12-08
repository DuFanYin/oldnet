// swarm-client: sends requests to a run and records when every token arrives.
//
// usage: swarm-client --plan <plan file> --node <id> --listen <ip:port> --requests <file> [--n-gen 64]
//                     [--concurrency 1] [--stall-ms 3000] [--out <results file>]
//   requests: one prompt per line, as token ids
//   results: one line per request: "<seq> <sent ns> <n tokens>" then "<token>:<arrival ns>" pairs,
//   times on CLOCK_MONOTONIC (engine/analyze.py reads them; engine/run.py checks the tokens)
// Requests go to node --node, which passes them to the owner (seat 0's primary); the owner connects
// back to --listen and pushes the tokens, each with its index (the design notes,
// section 9). A token that came already is dropped. When the owner changes, the new one says so
// (MSG_HERE) and the client tells it what it has (MSG_RESUME); if nothing (no token, no keepalive)
// comes for --stall-ms, the client asks 16 nodes picked at random who seat 0's primary is, goes to
// it if it is another, and tells it what it has either way (the design notes, 7.7:
// a lost output or link is slower, never stuck). Up to --concurrency requests are in flight. After
// the last, the run is told to stop.
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <memory>
#include <string>
#include <vector>

#include "net.h"
#include "util.h"
#include "view.h"

struct Req {
	std::vector<int32_t> prompt;
	uint64_t sent = 0;
	std::vector<int32_t> toks;
	std::vector<uint64_t> at;
	bool done = false;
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
	std::string planfile, reqfile, outfile, listen;
	int first = 0, n_gen = 64, conc = 1, stall_ms = 3000;
	for (int i = 1; i + 1 < argc; i += 2) {
		std::string a = argv[i];
		if (a == "--plan") planfile = argv[i + 1];
		else if (a == "--node") first = atoi(argv[i + 1]);
		else if (a == "--listen") listen = argv[i + 1];
		else if (a == "--requests") reqfile = argv[i + 1];
		else if (a == "--n-gen") n_gen = atoi(argv[i + 1]);
		else if (a == "--concurrency") conc = atoi(argv[i + 1]);
		else if (a == "--stall-ms") stall_ms = atoi(argv[i + 1]);
		else if (a == "--out") outfile = argv[i + 1];
		else die("unknown option %s", a.c_str());
	}
	const size_t colon = listen.rfind(':');
	if (planfile.empty() || colon == std::string::npos || reqfile.empty() || n_gen <= 0 || conc <= 0)
		die("usage: swarm-client --plan f --node id --listen ip:port --requests f [--n-gen N] [--concurrency S] "
		    "[--stall-ms ms] [--out f]");
	const std::string my_ip = listen.substr(0, colon);
	const int my_port = atoi(listen.c_str() + colon + 1);

	std::vector<std::pair<std::string, int>> nodes;		// from the plan's node lines
	FILE *pf = fopen(planfile.c_str(), "r");
	if (!pf)
		die("cannot read %s", planfile.c_str());
	char pl[1024];
	while (fgets(pl, sizeof(pl), pf)) {
		int id, port;
		char ip[64];
		if (sscanf(pl, "node %d %63s %d", &id, ip, &port) == 3)
			nodes.emplace_back(ip, port);
	}
	fclose(pf);
	if (first < 0 || first >= (int)nodes.size())
		die("node %d is not in the plan", first);

	std::vector<Req> reqs;
	FILE *f = fopen(reqfile.c_str(), "r");
	if (!f)
		die("cannot read %s", reqfile.c_str());
	char *line = nullptr;		// a long prompt's line is long: getline grows the buffer
	size_t cap = 0;
	while (getline(&line, &cap, f) > 0) {
		std::vector<int32_t> p = ids_of(line);
		if (!p.empty())
			reqs.push_back(Req{ p, 0, {}, {}, false });
	}
	free(line);
	fclose(f);
	if (reqs.empty())
		die("%s has no requests", reqfile.c_str());

	const int lfd = listen_on(my_ip, my_port);
	int owner = first;				// the node requests go to: the owner once known
	std::unique_ptr<Sender> out;
	auto go_to = [&](int n) {
		if (out) {
			out->stop();
			out.reset();
		}
		const int fd = connect_to(nodes[n].first, nodes[n].second, 5000, false);
		if (fd < 0)
			return false;
		out = std::make_unique<Sender>();
		out->start(fd, nullptr);
		out->send(make_msg(MSG_HELLO, 0, ROLE_CLIENT, 0, 0));
		owner = n;
		return true;
	};
	if (!go_to(first))
		die("cannot reach node %d", first);
	auto address = [&](std::vector<char> &d) {
		const int32_t port = my_port;
		d.insert(d.end(), (const char *)&port, (const char *)&port + sizeof(port));
		d.insert(d.end(), my_ip.begin(), my_ip.end());
	};
	size_t next = 0, finished = 0;
	auto send_next = [&]() {
		Req &r = reqs[next];
		Msg m = make_msg(MSG_REQUEST, next + 1, n_gen, 0, r.prompt.size());
		m.data.assign((const char *)r.prompt.data(), (const char *)(r.prompt.data() + r.prompt.size()));
		address(m.data);
		r.sent = now_ns();
		out->send(std::move(m));
		next++;
	};
	auto resume = [&]() {		// what it has, to the owner it now talks to
		for (size_t i = 0; i < next; i++) {
			Req &r = reqs[i];
			if (r.done)
				continue;
			Msg m = make_msg(MSG_RESUME, i + 1, n_gen, 0, r.prompt.size());
			m.data.assign((const char *)r.prompt.data(), (const char *)(r.prompt.data() + r.prompt.size()));
			const int32_t k = r.toks.size();
			m.data.insert(m.data.end(), (const char *)&k, (const char *)&k + sizeof(k));
			m.data.insert(m.data.end(), (const char *)r.toks.data(), (const char *)(r.toks.data() + k));
			address(m.data);
			out->send(std::move(m));
		}
	};
	while (next < reqs.size() && next < (size_t)conc)
		send_next();

	std::vector<pollfd> fds = { { lfd, POLLIN, 0 } };
	std::map<int, int> from;			// an owner's connection -> its node
	uint64_t heard = now_ns();
	while (finished < reqs.size()) {
		if (poll(fds.data(), fds.size(), 100) < 0 && errno != EINTR)
			die("poll: %s", strerror(errno));
		for (size_t i = 0; i < fds.size(); i++) {
			if (!(fds[i].revents & (POLLIN | POLLHUP | POLLERR)))
				continue;
			if (i == 0) {
				const int c = accept_one(lfd);
				Msg hello;
				if (!read_msg(c, hello) || hello.h.type != MSG_HELLO || hello.h.step != ROLE_OWNER) {
					close(c);
					continue;
				}
				from[c] = hello.h.pos;
				fds.push_back({ c, POLLIN, 0 });
				continue;
			}
			Msg m;
			if (!read_msg(fds[i].fd, m)) {
				close(fds[i].fd);
				from.erase(fds[i].fd);
				fds.erase(fds.begin() + i);
				i--;
				continue;
			}
			const uint64_t t = now_ns();
			if (m.h.type == MSG_KEEPALIVE) {
				if (from[fds[i].fd] == owner)
					heard = t;
				continue;
			}
			if (m.h.type == MSG_HERE) {		// a new owner
				const int n = m.h.pos;
				if (n != owner || !out || out->dead)
					go_to(n);
				resume();
				heard = t;
				continue;
			}
			if (m.h.type != MSG_OUTPUT || m.h.seq < 1 || m.h.seq > reqs.size())
				continue;
			heard = t;
			Req &r = reqs[m.h.seq - 1];
			if (r.done || m.h.step != r.toks.size() + 1)
				continue;		// had it already (or out of order: it comes again after RESUME)
			int32_t tok;
			memcpy(&tok, m.data.data(), sizeof(tok));
			r.toks.push_back(tok);
			r.at.push_back(t);
			if (r.toks.size() >= (size_t)n_gen) {
				r.done = true;
				finished++;
				if (next < reqs.size())
					send_next();
			}
		}
		if (finished < reqs.size() && now_ns() - heard > (uint64_t)stall_ms * 1000000) {
			// nothing for too long: who is seat 0's primary now? (16 nodes at random)
			std::vector<std::pair<std::string, int>> addrs = nodes;
			static std::mt19937 rng(12345);
			std::shuffle(addrs.begin(), addrs.end(), rng);
			if (addrs.size() > 16)
				addrs.resize(16);
			Msg hello = make_msg(MSG_HELLO, 0, ROLE_PROBE, -1, 0);
			hello.h.to = 0;
			const std::vector<Msg> got = probe_many(addrs, hello, 1000);
			uint32_t best_gen = 0;
			int who = -1;
			for (const Msg &p : got) {
				const size_t head = sizeof(uint64_t) + sizeof(int32_t);
				if (p.h.type != MSG_PONG || p.data.size() <= head)
					continue;
				int q;
				Entry e;
				if (!unpack_entry(p.data.data() + head, p.data.size() - head, q, e) || q != 0)
					continue;
				if (e.gen >= best_gen && e.primary() >= 0) {
					best_gen = e.gen;
					who = e.primary();
				}
			}
			if (who >= 0 && (who != owner || !out || out->dead)) {
				fprintf(stderr, "client: the owner is node %d now\n", who);
				go_to(who);
			}
			if (out && !out->dead)
				resume();		// what it has, to the owner (the same one too)
			heard = now_ns();
		}
	}
	Msg sd = make_msg(MSG_SHUTDOWN, 0, 0, 0, 0);
	sd.h.flags = 1;
	if (out && !out->dead)
		out->send(std::move(sd));
	if (out)
		out->stop();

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
