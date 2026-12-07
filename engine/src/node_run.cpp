// A node of the pipeline: its layers or rows of the output head, its sequences' state, and the
// messages between nodes (the design notes, the design notes section 5).
// Node 0 is the entry (client requests, the embeddings). The nodes with layers pass the hidden
// state along; the last of them either holds the whole head or sends the last position's state
// to the nodes holding rows of it. Every node with rows sends its best token (id and logit) to
// node 0, which takes the best of them: the same token as greedy sampling over all logits.
#include "node_run.h"

#include <poll.h>
#include <unistd.h>

#include <cstring>
#include <deque>
#include <map>
#include <memory>

#include "ggml-cpu.h"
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
		int used = 0;
		if (sscanf(line, "node %d %63s %d%n", &n.id, ip, &n.port, &used) == 3) {
			n.ip = ip;
			n.part.first = -1;		// nothing unless listed
			n.part.head_lo = n.part.head_hi = 0;
			const char *rest = line + used;
			char what[16];
			long long x, y;
			int k = 0;
			while (sscanf(rest, "%15s %lld %lld%n", what, &x, &y, &k) == 3) {
				if (!strcmp(what, "layers")) {
					n.part.first = x;
					n.part.last = y;
				} else if (!strcmp(what, "head")) {
					n.part.head_lo = x;
					n.part.head_hi = y;
				} else
					die("%s: node %d: unknown %s", path.c_str(), n.id, what);
				rest += k;
			}
			std::string left = rest;
			left.erase(0, left.find_first_not_of(" \t\n"));
			left.erase(left.find_last_not_of(" \t\n") + 1);
			if (!left.empty())
				die("%s: node %d: cannot read \"%s\" (expected layers <a> <b>, head <lo> <hi>)", path.c_str(),
				    n.id, left.c_str());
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

// Who does what in a plan, checked against the model: the layers in order over nodes 0..n_stages-1,
// the rows of the head in order over `heads`, which is the last node with layers alone (it holds
// all rows) or nodes after it with no layers.
struct Roles {
	int n_stages = 0;
	std::vector<int> heads;
};

Roles roles(const Plan &plan, int n_layer, int64_t n_vocab)
{
	Roles r;
	int next_layer = 0;
	int64_t next_row = 0;
	for (const NodeSpec &n : plan.nodes) {
		const Part &p = n.part;
		const bool layers = p.first >= 0, rows = p.head_lo < p.head_hi;
		if (!layers && !rows)
			die("plan: node %d has neither layers nor rows of the head", n.id);
		if (layers) {
			if (r.n_stages != n.id || p.first != next_layer || p.last < p.first || p.last >= n_layer)
				die("plan: node %d: layers %d-%d, expected the nodes with layers first, in order from layer %d",
				    n.id, p.first, p.last, next_layer);
			r.n_stages++;
			next_layer = p.last + 1;
		}
		if (rows) {
			if (p.head_lo != next_row || p.head_hi > n_vocab)
				die("plan: node %d: rows %lld-%lld, expected rows in order from %lld", n.id, (long long)p.head_lo,
				    (long long)p.head_hi, (long long)next_row);
			if (layers && !(p.last == n_layer - 1 && p.head_lo == 0 && p.head_hi == n_vocab))
				die("plan: node %d: a node with layers holds the head only with the last layer and all rows", n.id);
			r.heads.push_back(n.id);
			next_row = p.head_hi;
		}
	}
	if (next_layer != n_layer || next_row != n_vocab)
		die("plan: layers end at %d of %d, rows at %lld of %lld", next_layer, n_layer, (long long)next_row,
		    (long long)n_vocab);
	return r;
}

struct Seq {
	std::unique_ptr<State> st;
	uint32_t n_gen = 0, generated = 0;	// node 0: tokens to generate, generated so far
	int parts = 0;				// node 0: answers of the head for this step so far,
	uint32_t part_step = 0;			// for which step, and the best of them
	int32_t best = -1;
	float best_logit = 0;
};

struct Node {
	const Plan &plan;
	int id;
	Roles ro;
	bool entry = false, stage = false, last_stage = false;
	Model m;
	ggml_backend_t be = nullptr;
	std::unique_ptr<Runner> r;
	Trace trace;
	std::map<int, std::unique_ptr<Sender>> out;	// by the node they go to
	Sender client;
	std::map<uint32_t, Seq> seqs;
	std::deque<Msg> inbox;
	bool shutting = false;

	Node(const Plan &p, int id_) : plan(p), id(id_), entry(id_ == 0) {}

	// the nodes this one sends to
	std::vector<int> dests() const
	{
		if (stage && !last_stage)
			return { id + 1 };
		if (last_stage && !m.has_head)
			return ro.heads;
		return { 0 };		// its best token, to node 0
	}

	void send(int to, Msg &&msg)
	{
		if (to == id)
			inbox.push_front(std::move(msg));	// to itself (a single node is its own ring)
		else
			out.at(to)->send(std::move(msg));
	}

	State &state(uint32_t seq)
	{
		Seq &s = seqs[seq];
		if (!s.st) {
			s.st = std::make_unique<State>();
			s.st->init(m, be, plan.ctx);
		}
		return *s.st;
	}

	void best_token(uint32_t seq, uint32_t stepno, int32_t pos, const std::vector<float> &logits)
	{
		const int32_t best = greedy(logits.data(), (int)logits.size());
		const int32_t tok = (int32_t)m.head_lo + best;
		Msg tk = make_msg(MSG_TOKEN, seq, stepno, pos, 1);
		tk.data.resize(sizeof(int32_t) + sizeof(float));
		memcpy(tk.data.data(), &tok, sizeof(int32_t));
		memcpy(tk.data.data() + sizeof(int32_t), &logits[best], sizeof(float));
		send(0, std::move(tk));
	}

	// one step of a sequence through this node's layers; pass the result on
	void step(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, const float *hidden)
	{
		State &st = state(seq);
		const int pos = st.n_past;
		StepOut res;
		uint64_t t = now_ns();
		r->step(st, { tokens, hidden, T, false }, res);
		trace.add(EV_COMPUTE, seq, stepno, (uint32_t)r->build_ns, r->compute_ns, t);
		if (m.has_head) {
			best_token(seq, stepno, pos + T, res.logits);
			return;
		}
		const size_t col = res.hidden.size() / T;	// one position's state
		if (!last_stage) {
			Msg fw = make_msg(MSG_FORWARD, seq, stepno, pos, T);
			const size_t tb = (size_t)T * sizeof(int32_t), hb = res.hidden.size() * sizeof(float);
			fw.data.resize(tb + hb);
			memcpy(fw.data.data(), tokens, tb);
			memcpy(fw.data.data() + tb, res.hidden.data(), hb);
			send(id + 1, std::move(fw));
			return;
		}
		for (int h : ro.heads) {	// the head needs the last position only
			Msg fw = make_msg(MSG_FORWARD, seq, stepno, pos + T - 1, 1);
			fw.data.resize(sizeof(int32_t) + col * sizeof(float));
			memcpy(fw.data.data(), &tokens[T - 1], sizeof(int32_t));
			memcpy(fw.data.data() + sizeof(int32_t), res.hidden.data() + col * (T - 1), col * sizeof(float));
			send(h, std::move(fw));
		}
	}

	void end_seq(uint32_t seq)
	{
		seqs.erase(seq);
		if (!last_stage)
			send(id + 1, make_msg(MSG_END, seq, 0, 0, 0));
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
			const int32_t *tokens = (const int32_t *)msg.data.data();
			const float *hidden = (const float *)(msg.data.data() + (size_t)h.T * sizeof(int32_t));
			if (!stage) {		// rows of the head only
				StepOut res;
				uint64_t t = now_ns();
				r->head(hidden, h.T, res);
				trace.add(EV_COMPUTE, h.seq, h.step, (uint32_t)r->build_ns, r->compute_ns, t);
				best_token(h.seq, h.step, h.pos + h.T, res.logits);
				break;
			}
			State &st = state(h.seq);
			if (h.pos != st.n_past)
				die("sequence %u: step at position %d, node %d is at %d", h.seq, h.pos, id, st.n_past);
			step(h.seq, h.step, tokens, h.T, hidden);
			break;
		}
		case MSG_TOKEN: {	// node 0: one node's best token of the head's rows it holds
			if (!entry)
				die("a token reached node %d", id);
			auto it = seqs.find(h.seq);
			if (it == seqs.end())
				die("node %d: a token for sequence %u, which is not running", id, h.seq);
			Seq &s = it->second;
			int32_t tok;
			float logit;
			memcpy(&tok, msg.data.data(), sizeof(tok));
			memcpy(&logit, msg.data.data() + sizeof(tok), sizeof(logit));
			if (s.parts == 0) {
				s.part_step = h.step;
				s.best = tok;
				s.best_logit = logit;
			} else {
				if (h.step != s.part_step)
					die("sequence %u: a token of step %u while step %u is open", h.seq, h.step, s.part_step);
				if (logit > s.best_logit || (logit == s.best_logit && tok < s.best)) {	// the first maximum
					s.best = tok;
					s.best_logit = logit;
				}
			}
			if (++s.parts < (int)ro.heads.size())
				break;
			s.parts = 0;
			tok = s.best;
			s.generated++;
			const bool last = s.generated >= s.n_gen;
			Msg o = make_msg(MSG_OUTPUT, h.seq, s.generated, h.pos, last ? 1 : 0);
			o.data.resize(sizeof(tok));
			memcpy(o.data.data(), &tok, sizeof(tok));
			client.send(std::move(o));
			if (last)
				end_seq(h.seq);
			else
				step(h.seq, s.generated, &tok, 1, nullptr);
			break;
		}
		case MSG_END:
			if (!stage)
				die("node %d has no sequences to end", id);
			end_seq(h.seq);
			break;
		case MSG_SHUTDOWN:
			for (auto &[to, s] : out)
				if (to != 0)
					s->send(make_msg(MSG_SHUTDOWN, 0, 0, 0, 0));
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
		m.load(plan.model, me.part, true);
		ro = roles(plan, m.hp.n_layer, m.hp.n_vocab);
		stage = m.has_layers();
		last_stage = stage && id == ro.n_stages - 1;
		if (entry != m.has_embd)
			die("node %d: the entry node must hold layer 0", id);
		be = ggml_backend_cpu_init();
		ggml_backend_cpu_set_n_threads(be, plan.threads);
		r = std::make_unique<Runner>(m, be);
		std::string what = stage ? strf("layers %d-%d", m.first, m.last) : std::string("");
		if (m.has_head)
			what += strf("%shead rows %lld-%lld", stage ? ", " : "", (long long)m.head_lo, (long long)m.head_hi);
		fprintf(stderr, "node %d: %s%s, %.2f GiB (%.2f repacked, %.2f private)\n", id, what.c_str(),
			entry ? ", entry" : "", m.w.bytes / 1073741824.0, m.w.repacked / 1073741824.0, m.w.priv / 1073741824.0);

		int lfd = listen_on(me.ip, me.port);
		printf("ready\n");
		fflush(stdout);
		for (int to : dests()) {
			if (to == id)
				continue;
			const NodeSpec &nx = plan.nodes[to];
			auto s = std::make_unique<Sender>();
			s->start(connect_to(nx.ip, nx.port, 600000), &trace);
			s->send(make_msg(MSG_HELLO, 0, ROLE_UPSTREAM, 0, 0));
			out[to] = std::move(s);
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
		for (auto &[to, s] : out)
			s->stop();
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
