// A node of the pipeline: its layers, its sequences' state, and the messages around the ring
// (the design notes). Node 0 is the entry (client requests, the embeddings), the
// last node has the output head and samples; the sampled token goes back to node 0.
#include "node_run.h"

#include <poll.h>
#include <unistd.h>

#include <cstring>
#include <deque>
#include <map>
#include <memory>

#include "ggml-cpu.h"
#include "model.h"
#include "net.h"
#include "util.h"

Plan read_plan(const std::string &path)
{
	Plan p;
	FILE *f = fopen(path.c_str(), "r");
	if (!f)
		die("cannot read the plan %s", path.c_str());
	char line[1024];
	while (fgets(line, sizeof(line), f)) {
		char key[64], a[512], ip[64];
		NodeSpec n;
		if (sscanf(line, "node %d %63s %d %d %d", &n.id, ip, &n.port, &n.first, &n.last) == 5) {
			n.ip = ip;
			if (n.id != (int)p.nodes.size())
				die("%s: nodes must be listed in order", path.c_str());
			p.nodes.push_back(n);
		} else if (sscanf(line, "%63s %511s", key, a) == 2) {
			std::string k = key;
			if (k == "model")
				p.model = a;
			else if (k == "ctx")
				p.ctx = atoi(a);
			else if (k == "threads")
				p.threads = atoi(a);
			else if (k == "trace")
				p.trace_dir = a;
			else if (k[0] != '#')
				die("%s: unknown key %s", path.c_str(), key);
		}
	}
	fclose(f);
	if (p.model.empty() || p.nodes.empty())
		die("%s: needs a model and nodes", path.c_str());
	return p;
}

namespace {

struct Seq {
	std::unique_ptr<State> st;
	uint32_t n_gen = 0, generated = 0;	// node 0: tokens to generate, generated so far
};

struct Node {
	const Plan &plan;
	int id, N;
	bool entry, head;
	Model m;
	ggml_backend_t be = nullptr;
	std::unique_ptr<Runner> r;
	Trace trace;
	Sender down, client;
	std::map<uint32_t, Seq> seqs;
	std::deque<Msg> inbox;
	bool shutting = false;

	Node(const Plan &p, int id_) : plan(p), id(id_), N(p.nodes.size()), entry(id_ == 0) {}

	State &state(uint32_t seq)
	{
		Seq &s = seqs[seq];
		if (!s.st) {
			s.st = std::make_unique<State>();
			s.st->init(m, be, plan.ctx);
		}
		return *s.st;
	}

	// one step of a sequence; pass the result on
	void step(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, const float *hidden)
	{
		State &st = state(seq);
		const int pos = st.n_past;
		StepOut out;
		uint64_t t = now_ns();
		r->step(st, { tokens, hidden, T, false }, out);
		trace.add(EV_COMPUTE, seq, stepno, (uint32_t)r->build_ns, r->compute_ns, t);
		if (head) {
			const int32_t best = greedy(out.logits.data(), m.hp.n_vocab);
			Msg tk = make_msg(MSG_TOKEN, seq, stepno, pos + T, 1);
			tk.data.resize(sizeof(int32_t));
			memcpy(tk.data.data(), &best, sizeof(int32_t));
			if (N == 1)
				inbox.push_front(std::move(tk));	// a single node is its own ring
			else
				down.send(std::move(tk));
			return;
		}
		Msg fw = make_msg(MSG_FORWARD, seq, stepno, pos, T);
		const size_t tb = (size_t)T * sizeof(int32_t), hb = out.hidden.size() * sizeof(float);
		fw.data.resize(tb + hb);
		memcpy(fw.data.data(), tokens, tb);
		memcpy(fw.data.data() + tb, out.hidden.data(), hb);
		down.send(std::move(fw));
	}

	void end_seq(uint32_t seq)
	{
		seqs.erase(seq);
		if (!head)
			down.send(make_msg(MSG_END, seq, 0, 0, 0));
	}

	void handle(Msg &msg)
	{
		const MsgHeader &h = msg.h;
		switch (h.type) {
		case MSG_REQUEST: {
			if (!entry)
				die("a request reached node %d", id);
			if (seqs.count(h.seq))
				die("request %u is already running", h.seq);
			Seq &s = seqs[h.seq];
			s.n_gen = h.step;
			if (s.n_gen == 0)
				die("request %u asks for no tokens", h.seq);
			step(h.seq, 0, (const int32_t *)msg.data.data(), h.T, nullptr);
			break;
		}
		case MSG_FORWARD: {
			State &st = state(h.seq);
			if (h.pos != st.n_past)
				die("sequence %u: step at position %d, node %d is at %d", h.seq, h.pos, id, st.n_past);
			const int32_t *tokens = (const int32_t *)msg.data.data();
			const float *hidden = (const float *)(msg.data.data() + (size_t)h.T * sizeof(int32_t));
			step(h.seq, h.step, tokens, h.T, hidden);
			break;
		}
		case MSG_TOKEN: {
			if (!entry)
				die("a token reached node %d", id);
			auto it = seqs.find(h.seq);
			if (it == seqs.end())
				die("node %d: a token for sequence %u, which is not running", id, h.seq);
			Seq &s = it->second;
			int32_t tok;
			memcpy(&tok, msg.data.data(), sizeof(tok));
			s.generated++;
			const bool last = s.generated >= s.n_gen;
			Msg o = make_msg(MSG_OUTPUT, h.seq, s.generated, h.pos, last ? 1 : 0);
			o.data = msg.data;
			client.send(std::move(o));
			if (last)
				end_seq(h.seq);
			else
				step(h.seq, s.generated, &tok, 1, nullptr);
			break;
		}
		case MSG_END:
			end_seq(h.seq);
			break;
		case MSG_SHUTDOWN:
			if (N > 1 && !head)
				down.send(make_msg(MSG_SHUTDOWN, 0, 0, 0, 0));
			shutting = true;
			break;
		default:
			die("node %d: unexpected message type %u", id, h.type);
		}
	}

	int run()
	{
		const NodeSpec &me = plan.nodes[id];
		trace.node = id;
		m.load(plan.model, me.first, me.last, true);
		head = m.has_head;
		if (entry != m.has_embd)
			die("node %d: the entry node must hold layer 0", id);
		be = ggml_backend_cpu_init();
		ggml_backend_cpu_set_n_threads(be, plan.threads);
		r = std::make_unique<Runner>(m, be);
		fprintf(stderr, "node %d: layers %d-%d%s%s, %.2f GiB (%.2f repacked, %.2f private)\n", id, me.first, me.last,
			entry ? ", entry" : "", head ? ", head" : "", m.w.bytes / 1073741824.0, m.w.repacked / 1073741824.0,
			m.w.priv / 1073741824.0);

		int lfd = listen_on(me.ip, me.port);
		printf("ready\n");
		fflush(stdout);
		if (N > 1) {
			const NodeSpec &nx = plan.nodes[(id + 1) % N];
			int fd = connect_to(nx.ip, nx.port, 600000);
			down.start(fd, &trace);
			down.send(make_msg(MSG_HELLO, 0, ROLE_UPSTREAM, 0, 0));
		}

		std::vector<pollfd> fds = { { lfd, POLLIN, 0 } };
		while (!shutting) {
			if (!inbox.empty()) {
				Msg msg = std::move(inbox.front());
				inbox.pop_front();
				handle(msg);
				continue;
			}
			if (poll(fds.data(), fds.size(), -1) < 0)
				continue;
			for (size_t i = 0; i < fds.size(); i++) {
				if (!(fds[i].revents & (POLLIN | POLLHUP)))
					continue;
				if (fds[i].fd == lfd) {
					int fd = accept_one(lfd);
					Msg hello;
					if (!read_msg(fd, hello) || hello.h.type != MSG_HELLO)
						die("node %d: a connection without hello", id);
					if (hello.h.step == ROLE_CLIENT) {
						if (!entry)
							die("a client connected to node %d", id);
						client.start(fd, &trace);
					}
					fds.push_back({ fd, POLLIN, 0 });
					continue;
				}
				Msg msg;
				if (!read_msg(fds[i].fd, msg)) {	// the peer closed
					fds.erase(fds.begin() + i);
					i--;
					continue;
				}
				trace.add(EV_RECV, msg.h.seq, msg.h.step, msg.h.type, msg.h.sent_ns);
				inbox.push_back(std::move(msg));
			}
		}
		if (!plan.trace_dir.empty())
			trace.write(strf("%s/node%d.trace", plan.trace_dir.c_str(), id));
		down.stop();
		client.stop();
		close(lfd);
		fprintf(stderr, "node %d: done\n", id);
		return 0;
	}
};

} // namespace

int run_node(const Plan &plan, int id)
{
	if (id < 0 || id >= (int)plan.nodes.size())
		die("node %d is not in the plan", id);
	Node n(plan, id);
	return n.run();
}
