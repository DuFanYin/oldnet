// A node of the pipeline: its layers or rows of the output head, its sequences' state, and the
// messages between nodes (the design notes, the design notes section 5).
// Node 0 is the entry (client requests, the embeddings). The nodes with layers pass the hidden
// state along; the last of them either holds the whole head or sends the last position's state
// to the nodes holding rows of it. Every node with rows sends its best token (id and logit) to
// node 0, which takes the best of them: the same token as greedy sampling over all logits.
// With split layers (the design notes) groups of P nodes take the place of single
// nodes: each node computes its share of every layer and sums the partial results with its group
// (MSG_PARTIAL, NetExchange), rank r passes the state to rank r of the next group, and the last
// group's nodes send their best token to node 0. Node 0 alone decides what group 0 computes next:
// it hands the rest of group 0 each request, each next token (MSG_STEP) and each end, over one
// connection per node, so all of group 0 steps the sequences in the same order (with several
// requests in flight, nodes starting different steps would wait for each other's parts forever),
// and every later group follows its rank of the group before.
#include "node_run.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>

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
				rest += k;
				if (!strcmp(what, "layers")) {
					n.part.first = x;
					n.part.last = y;
				} else if (!strcmp(what, "head")) {
					n.part.head_lo = x;
					n.part.head_hi = y;
				} else if (!strcmp(what, "split") && sscanf(rest, "%d%n", &n.part.P, &k) == 1) {
					n.group = x;
					n.part.rank = y;
					rest += k;
				} else
					die("%s: node %d: unknown %s", path.c_str(), n.id, what);
			}
			std::string left = rest;
			left.erase(0, left.find_first_not_of(" \t\n"));
			left.erase(left.find_last_not_of(" \t\n") + 1);
			if (!left.empty())
				die("%s: node %d: cannot read \"%s\" (expected layers <a> <b>, head <lo> <hi>, split <g> <r> <P>)", path.c_str(),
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
			else if (k == "pad") {
				if (sscanf(line, "%*s %lf %lf %lf", &p.pad_ops, &p.pad_sw, &p.pad_bw) != 3 || p.pad_ops < 0 ||
				    p.pad_sw < 0 || p.pad_bw <= 0)
					die("%s: pad <ops> <sw> <GB/s>: two factors of 0 or more, the node's bandwidth", path.c_str());
			}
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
	int P = 1;				// split layers: nodes per layer
	std::vector<std::vector<int>> groups;	// split layers: the nodes of each group, by rank
};

// split layers: groups of P nodes in order (node id = group * P + rank), each with the same layers,
// the groups' layers in order; the last group's nodes hold the head's rows in rank order
Roles split_roles(const Plan &plan, int n_layer, int64_t n_vocab)
{
	Roles r;
	r.P = plan.nodes[0].part.P;
	if (r.P < 2)
		die("plan: split layers over %d node(s): at least 2 (one is a pipeline)", r.P);
	int next_layer = 0;
	for (const NodeSpec &n : plan.nodes) {
		const Part &p = n.part;
		const int g = n.id / r.P, rank = n.id % r.P;
		if (n.group != g || p.rank != rank || p.P != r.P || p.first < 0)
			die("plan: node %d: split %d %d %d, layers %d-%d; expected group %d rank %d of %d, with layers", n.id,
			    n.group, p.rank, p.P, p.first, p.last, g, rank, r.P);
		if (rank == 0) {
			if (p.first != next_layer || p.last < p.first || p.last >= n_layer)
				die("plan: group %d: layers %d-%d, expected from layer %d", g, p.first, p.last, next_layer);
			next_layer = p.last + 1;
			r.groups.push_back({});
		} else if (p.first != plan.nodes[n.id - rank].part.first || p.last != plan.nodes[n.id - rank].part.last)
			die("plan: node %d: the layers of its group's rank 0", n.id);
		r.groups.back().push_back(n.id);
	}
	if (next_layer != n_layer || (int)plan.nodes.size() % r.P)
		die("plan: layers end at %d of %d, %zu nodes in groups of %d", next_layer, n_layer, plan.nodes.size(), r.P);
	int64_t next_row = 0;
	for (const NodeSpec &n : plan.nodes) {
		const bool rows = n.part.head_lo < n.part.head_hi, last = n.group == (int)r.groups.size() - 1;
		if (rows != last || (rows && n.part.head_lo != next_row))
			die("plan: node %d: rows %lld-%lld; the last group's nodes hold the rows in order from %lld", n.id,
			    (long long)n.part.head_lo, (long long)n.part.head_hi, (long long)next_row);
		if (rows) {
			r.heads.push_back(n.id);
			next_row = n.part.head_hi;
		}
	}
	if (next_row != n_vocab)
		die("plan: rows end at %lld of %lld", (long long)next_row, (long long)n_vocab);
	r.n_stages = plan.nodes.size();
	return r;
}

Roles roles(const Plan &plan, int n_layer, int64_t n_vocab)
{
	if (plan.nodes[0].group >= 0)
		return split_roles(plan, n_layer, n_vocab);
	Roles r;
	int next_layer = 0;
	int64_t next_row = 0;
	for (const NodeSpec &n : plan.nodes) {
		const Part &p = n.part;
		const bool layers = p.first >= 0, rows = p.head_lo < p.head_hi;
		if (n.group >= 0)
			die("plan: node %d has split layers, node 0 does not", n.id);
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

// Messages for the main thread: from the receiver thread as they arrive, and from the node itself.
struct Inbox {
	std::mutex mu;
	std::condition_variable cv;
	std::deque<Msg> q;

	void push(Msg &&m, bool front = false)
	{
		{
			std::lock_guard<std::mutex> g(mu);
			if (front)
				q.push_front(std::move(m));
			else
				q.push_back(std::move(m));
		}
		cv.notify_one();
	}

	Msg pop()
	{
		std::unique_lock<std::mutex> g(mu);
		cv.wait(g, [this] { return !q.empty(); });
		Msg m = std::move(q.front());
		q.pop_front();
		return m;
	}
};

struct Seq {
	std::unique_ptr<State> st;
	uint32_t n_gen = 0, generated = 0;	// node 0: tokens to generate, generated so far
	int parts = 0;				// node 0: answers of the head for this step so far,
	uint32_t part_step = 0;			// for which step, and the best of them
	int32_t best = -1;
	float best_logit = 0;
};

struct Node;

// A split layer's sync over the network: send this node's part to the other nodes of its group,
// wait for theirs (messages for anything else wait in Node::later), add all in rank order.
struct NetExchange : Exchange {
	Node &n;
	uint32_t seq, stepno;
	int32_t pos;
	int T;
	NetExchange(Node &n_, uint32_t s, uint32_t st, int32_t p, int t) : n(n_), seq(s), stepno(st), pos(p), T(t) {}
	void sum(int il, int k, std::vector<float> &part) override;
};

struct Node {
	const Plan &plan;
	int id;
	Roles ro;
	bool entry = false, stage = false, last_stage = false;
	// split layers: this node's group and rank, the other nodes of its group, rank r of the next
	// group (-1 for the last)
	bool split = false;
	int group = -1, rank = 0, next = -1;
	std::vector<int> peers;
	std::map<std::tuple<uint32_t, int32_t, uint32_t>, std::vector<std::vector<float>>> parts;	// (seq, pos, sync)
	std::deque<Msg> later;		// messages that came while waiting for parts
	Model m;
	ggml_backend_t be = nullptr;
	std::unique_ptr<Runner> r;
	Trace trace;
	std::map<int, std::unique_ptr<Sender>> out;	// by the node they go to
	Sender client;
	std::map<uint32_t, Seq> seqs;
	Inbox inbox;
	bool shutting = false;

	Node(const Plan &p, int id_) : plan(p), id(id_), entry(id_ == 0) {}

	// the nodes this one sends to
	std::vector<int> dests() const
	{
		if (split) {
			std::vector<int> d = peers;
			if (next >= 0)
				d.push_back(next);
			if (last_stage && group > 0)	// its best token to node 0 (in group 0, a peer)
				d.push_back(0);
			return d;
		}
		if (stage && !last_stage)
			return { id + 1 };
		if (last_stage && !m.has_head)
			return ro.heads;
		return { 0 };		// its best token, to node 0
	}

	void send(int to, Msg &&msg)
	{
		if (to == id)
			inbox.push(std::move(msg), true);	// to itself (a single node is its own ring)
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

	// this node's best token of its rows, to node 0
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

	// one step of a sequence through this node's layers; pass the result on. final: the step
	// produces a token (a decode step, or a prompt's last piece)
	void step(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, const float *hidden, bool final = true)
	{
		State &st = state(seq);
		const int pos = st.n_past;
		StepOut res;
		uint64_t t = now_ns();
		StepIn in{ tokens, hidden, T, false };
		in.skip_head = !final;
		if (split) {
			NetExchange ex(*this, seq, stepno, pos, T);
			r->step_split(st, in, res, ex);
			trace.add(EV_COMPUTE, seq, stepno, (uint32_t)r->build_ns, r->compute_ns, t);
			trace.add(EV_SYNC, seq, stepno, r->graphs, r->wait_ns, t);
		} else {
			r->step(st, in, res);
			trace.add(EV_COMPUTE, seq, stepno, (uint32_t)r->build_ns, r->compute_ns, t);
		}
		if (plan.pad_ops > 0 || plan.pad_sw > 0)
			trace.add(EV_CPU, seq, stepno, (uint32_t)(r->pad_ns / 1000), r->mem_ns, t);
		if (m.has_head) {
			if (final)
				best_token(seq, stepno, pos + T, res.logits);
			return;
		}
		const size_t col = res.hidden.size() / T;	// one position's state
		if (!last_stage) {
			Msg fw = make_msg(final ? MSG_FORWARD : MSG_PREFILL, seq, stepno, pos, T);
			const size_t tb = (size_t)T * sizeof(int32_t), hb = res.hidden.size() * sizeof(float);
			fw.data.resize(tb + hb);
			memcpy(fw.data.data(), tokens, tb);
			memcpy(fw.data.data() + tb, res.hidden.data(), hb);
			send(split ? next : id + 1, std::move(fw));
			return;
		}
		if (!final)		// a prompt's piece before the last: nothing for the head
			return;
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
		if (split && entry)		// the rest of group 0 ends it when node 0 says so
			for (int to : peers)
				send(to, make_msg(MSG_END, seq, 0, 0, 0));
		if (!last_stage)
			send(split ? next : id + 1, make_msg(MSG_END, seq, 0, 0, 0));
	}

	// a partial result from another node of the group: (seq, pos, sync) -> by rank
	void keep_part(const Msg &msg)
	{
		const MsgHeader &h = msg.h;
		int32_t from, sync;
		if (msg.data.size() < 2 * sizeof(int32_t))
			die("node %d: a partial result of %zu bytes", id, msg.data.size());
		memcpy(&from, msg.data.data(), sizeof(from));
		memcpy(&sync, msg.data.data() + sizeof(from), sizeof(sync));
		auto &v = parts[{ h.seq, h.pos, (uint32_t)sync }];
		v.resize(ro.P);
		if (from < 0 || from >= ro.P || from == rank || !v[from].empty())
			die("node %d: a partial result from rank %d for sequence %u, sync %d", id, from, h.seq, sync);
		const float *f = (const float *)(msg.data.data() + 2 * sizeof(int32_t));
		v[from].assign(f, f + (msg.data.size() - 2 * sizeof(int32_t)) / sizeof(float));
	}

	void handle(Msg &msg)
	{
		const MsgHeader &h = msg.h;
		switch (h.type) {
		case MSG_REQUEST: {
			if (!entry && !(split && group == 0))
				die("a request reached node %d", id);
			if (split && entry)		// group 0 computes it together
				for (int to : peers)
					send(to, Msg(msg));
			if (seqs.count(h.seq))
				die("request %u is already running", h.seq);
			Seq &s = seqs[h.seq];
			s.n_gen = h.step;
			if (s.n_gen == 0)
				die("request %u asks for no tokens", h.seq);
			const int32_t *prompt = (const int32_t *)msg.data.data();
			for (int b0 = 0; b0 < h.T; b0 += UBATCH) {	// in pieces, as llama.cpp; they flow on at once
				const int n = std::min(UBATCH, h.T - b0);
				step(h.seq, 0, prompt + b0, n, nullptr, b0 + n == h.T);
			}
			break;
		}
		case MSG_FORWARD:
		case MSG_PREFILL: {
			const bool final = h.type == MSG_FORWARD;
			const int32_t *tokens = (const int32_t *)msg.data.data();
			const float *hidden = (const float *)(msg.data.data() + (size_t)h.T * sizeof(int32_t));
			if (!stage) {		// rows of the head only
				if (!final)
					die("node %d: a prompt piece reached a node without layers", id);
				StepOut res;
				uint64_t t = now_ns();
				r->head(hidden, h.T, res);
				trace.add(EV_COMPUTE, h.seq, h.step, (uint32_t)r->build_ns, r->compute_ns, t);
				if (plan.pad_ops > 0 || plan.pad_sw > 0)
					trace.add(EV_CPU, h.seq, h.step, (uint32_t)(r->pad_ns / 1000), r->mem_ns, t);
				best_token(h.seq, h.step, h.pos + h.T, res.logits);
				break;
			}
			State &st = state(h.seq);
			if (h.pos != st.n_past)
				die("sequence %u: step at position %d, node %d is at %d", h.seq, h.pos, id, st.n_past);
			step(h.seq, h.step, tokens, h.T, hidden, final);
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
			if (last) {
				end_seq(h.seq);
				break;
			}
			if (split)		// the rest of group 0 steps with it, in node 0's order
				for (int to : peers) {
					Msg st = make_msg(MSG_STEP, h.seq, s.generated, h.pos, 1);
					st.data.resize(sizeof(tok));
					memcpy(st.data.data(), &tok, sizeof(tok));
					send(to, std::move(st));
				}
			step(h.seq, s.generated, &tok, 1, nullptr);
			break;
		}
		case MSG_STEP: {	// split layers, group 0: node 0's next token for a sequence
			if (!split || group != 0 || entry)
				die("a step order reached node %d", id);
			int32_t tok;
			memcpy(&tok, msg.data.data(), sizeof(tok));
			step(h.seq, h.step, &tok, 1, nullptr);
			break;
		}
		case MSG_END:
			if (!stage)
				die("node %d has no sequences to end", id);
			end_seq(h.seq);
			break;
		case MSG_SHUTDOWN:
			if (split) {		// node 0 to its group, every node to rank r of the next group
				std::vector<int> to = entry ? peers : std::vector<int>{};
				if (next >= 0)
					to.push_back(next);
				for (int t : to)
					send(t, make_msg(MSG_SHUTDOWN, 0, 0, 0, 0));
			} else
				for (auto &[to, s] : out)
					if (to != 0)
						s->send(make_msg(MSG_SHUTDOWN, 0, 0, 0, 0));
			shutting = true;
			break;
		case MSG_PARTIAL:	// came before this node started that step
			keep_part(msg);
			break;
		default:
			die("node %d: unexpected message type %u", id, h.type);
		}
	}

	// The receiver thread: accepts connections and reads whole messages as they arrive (the
	// trace records when), for the main thread to take from the inbox; returns when woken.
	void receive(int lfd, int wake_fd)
	{
		prctl(PR_SET_TIMERSLACK, 1UL);	// waits of microseconds (pad), not the default 50 us more
		std::vector<pollfd> fds = { { lfd, POLLIN, 0 }, { wake_fd, POLLIN, 0 } };
		for (;;) {
			if (poll(fds.data(), fds.size(), -1) < 0) {
				if (errno == EINTR)
					continue;
				die("poll: %s", strerror(errno));
			}
			if (fds[1].revents)
				return;
			for (size_t i = 0; i < fds.size(); i++) {
				if (i == 1 || !(fds[i].revents & (POLLIN | POLLHUP)))
					continue;
				if (i == 0) {
					int fd = accept_one(lfd);
					Msg hello;
					if (!read_msg(fd, hello) || hello.h.type != MSG_HELLO)
						die("node %d: a connection without hello", id);
					if (hello.h.step == ROLE_CLIENT) {	// before its requests reach the inbox
						if (!entry)
							die("a client connected to node %d", id);
						client.start(fd, &trace);
					}
					fds.push_back({ fd, POLLIN, 0 });
					continue;
				}
				Msg msg;
				const uint64_t c0 = thread_cpu_ns();
				if (!read_msg(fds[i].fd, msg)) {	// the peer closed (the client's socket is its sender's to close)
					fds.erase(fds.begin() + i);
					i--;
					continue;
				}
				if (plan.pad_sw > 0)	// the slower machine reads it on another core: later, not busier
					sleep_ns((uint64_t)(plan.pad_sw * (thread_cpu_ns() - c0)));
				trace.add(EV_RECV, msg.h.seq, msg.h.step, msg.h.type, msg.h.sent_ns);
				inbox.push(std::move(msg));
			}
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
		split = me.group >= 0;
		if (split) {
			group = me.group;
			rank = me.part.rank;
			for (int p : ro.groups[group])
				if (p != id)
					peers.push_back(p);
			next = group + 1 < (int)ro.groups.size() ? ro.groups[group + 1][rank] : -1;
			last_stage = next < 0;
		}
		if ((split ? group == 0 : entry) != m.has_embd)
			die("node %d: the entry node (split: group 0) must hold layer 0", id);
		be = ggml_backend_cpu_init();
		ggml_backend_cpu_set_n_threads(be, plan.threads);
		r = std::make_unique<Runner>(m, be);
		r->pad_ops = plan.pad_ops;
		r->pad_sw = plan.pad_sw;
		r->pad_bw = plan.pad_bw;	// GB/s = bytes per ns
		std::string what = stage ? strf("layers %d-%d", m.first, m.last) : std::string("");
		if (m.has_head)
			what += strf("%shead rows %lld-%lld", stage ? ", " : "", (long long)m.head_lo, (long long)m.head_hi);
		fprintf(stderr, "node %d: %s%s, %.2f GiB (%.2f repacked, %.2f private)\n", id, what.c_str(),
			entry ? ", entry" : "", m.w.bytes / 1073741824.0, m.w.repacked / 1073741824.0, m.w.priv / 1073741824.0);

		int lfd = listen_on(me.ip, me.port);
		int wake[2];
		if (pipe2(wake, O_CLOEXEC) != 0)
			die("pipe: %s", strerror(errno));
		std::thread rx([&] { receive(lfd, wake[0]); });
		printf("ready\n");
		fflush(stdout);
		for (int to : dests()) {
			if (to == id)
				continue;
			const NodeSpec &nx = plan.nodes[to];
			auto s = std::make_unique<Sender>();
			s->pad = plan.pad_sw;
			s->start(connect_to(nx.ip, nx.port, 600000), &trace);
			s->send(make_msg(MSG_HELLO, 0, ROLE_UPSTREAM, 0, 0));
			out[to] = std::move(s);
		}

		while (!shutting) {
			Msg msg;
			if (!later.empty()) {
				msg = std::move(later.front());
				later.pop_front();
			} else
				msg = inbox.pop();
			handle(msg);
		}
		if (write(wake[1], "x", 1) != 1)
			die("cannot wake the receiver");
		rx.join();
		close(wake[0]);
		close(wake[1]);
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

void NetExchange::sum(int il, int k, std::vector<float> &part)
{
	const uint32_t sync = 2 * il + k;
	const auto key = std::make_tuple(seq, pos, sync);
	for (int to : n.peers) {
		Msg pm = make_msg(MSG_PARTIAL, seq, stepno, pos, T);
		const int32_t head[2] = { n.rank, (int32_t)sync };
		pm.data.resize(sizeof(head) + part.size() * sizeof(float));
		memcpy(pm.data.data(), head, sizeof(head));
		memcpy(pm.data.data() + sizeof(head), part.data(), part.size() * sizeof(float));
		n.send(to, std::move(pm));
	}
	auto have = [&] {
		auto it = n.parts.find(key);
		int got = 0;
		if (it != n.parts.end())
			for (const auto &v : it->second)
				got += !v.empty();
		return got == (int)n.peers.size();
	};
	while (!have()) {
		Msg msg = n.inbox.pop();
		if (msg.h.type == MSG_PARTIAL)
			n.keep_part(msg);
		else
			n.later.push_back(std::move(msg));
	}
	std::vector<std::vector<float>> &v = n.parts[key];
	v[n.rank] = std::move(part);
	for (const auto &x : v)
		if (x.size() != v[n.rank].size())
			die("node %d: partial results of %zu and %zu values", n.id, x.size(), v[n.rank].size());
	part = v[0];		// in rank order, the same on every node
	for (int r = 1; r < n.ro.P; r++)
		for (size_t i = 0; i < part.size(); i++)
			part[i] += v[r][i];
	n.parts.erase(key);
}

} // namespace

int run_node(const Plan &plan, int id)
{
	if (id < 0 || id >= (int)plan.nodes.size())
		die("node %d is not in the plan", id);
	Node n(plan, id);
	return n.run();
}
