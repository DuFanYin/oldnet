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
// and every later group follows its rank of the group before. With "multicast" in the plan a
// partial result goes out once to the group's multicast address (the switch copies it to every
// node), and one that does not come is asked for again over TCP (the design notes).
#include "node.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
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
#include "runner.h"
#include "util.h"

namespace {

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

	// the next message, if one comes within ns
	bool pop_for(uint64_t ns, Msg &m)
	{
		std::unique_lock<std::mutex> g(mu);
		if (!cv.wait_for(g, std::chrono::nanoseconds(ns), [this] { return !q.empty(); }))
			return false;
		m = std::move(q.front());
		q.pop_front();
		return true;
	}
};

// a partial result not in after this long (wall clock) is asked for again: it was sent by
// multicast and lost (or its node is still computing, and the request finds nothing to resend)
constexpr uint64_t RESEND_NS = 50000000;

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
	Links lk;
	bool entry = false, stage = false;
	// partial results from the other nodes of the group, kept as they came: (seq, pos, sync) -> by rank
	std::map<std::tuple<uint32_t, int32_t, uint32_t>, std::vector<Msg>> parts;
	std::deque<Msg> later;		// messages that came while waiting for parts
	std::map<uint32_t, std::pair<int32_t, uint32_t>> summed;	// seq -> (pos, sync) of its last sum done
	// multicast partial results (plan.multicast_port): the socket the receiver thread reads, the
	// sender, and the last ones sent, for MSG_RESEND (the receiver thread answers those)
	int mrx = -1;
	std::unique_ptr<Sender> mtx;
	std::mutex sent_mu;
	std::deque<Msg> sent;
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

	// the nodes this one sends to (not itself)
	std::vector<int> dests() const
	{
		std::vector<int> d = lk.peers;
		if (lk.next >= 0)
			d.push_back(lk.next);
		d.insert(d.end(), lk.heads.begin(), lk.heads.end());
		if (m.has_head)		// its best token, to node 0
			d.push_back(0);
		std::sort(d.begin(), d.end());
		d.erase(std::unique(d.begin(), d.end()), d.end());
		d.erase(std::remove(d.begin(), d.end(), id), d.end());
		return d;
	}

	// a message for every node in to
	void send_all(const std::vector<int> &to, const Msg &msg)
	{
		for (int t : to)
			send(t, Msg(msg));
	}

	// the last step's times (Runner::times), started at t, for engine/analyze.py
	void trace_step(uint32_t seq, uint32_t stepno, uint64_t t)
	{
		const StepTimes &x = r->times;
		trace.add(EV_STEP, seq, stepno, (uint32_t)(x.build / 1000), x.compute, t);
		trace.add(EV_SYNC, seq, stepno, x.graphs, x.wait, t);
		if (r->pad.on())
			trace.add(EV_CPU, seq, stepno, (uint32_t)(x.pad / 1000), x.mem, t);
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
		NetExchange ex(*this, seq, stepno, pos, T);
		r->step(st, in, res, lk.P > 1 ? &ex : nullptr);
		trace_step(seq, stepno, t);
		if (m.has_head) {
			if (final)
				best_token(seq, stepno, pos + T, res.logits);
			return;
		}
		const size_t col = res.hidden.size() / T;	// one position's state
		if (lk.next >= 0) {
			Msg fw = make_msg(final ? MSG_FORWARD : MSG_PREFILL, seq, stepno, pos, T);
			const size_t tb = (size_t)T * sizeof(int32_t), hb = res.hidden.size() * sizeof(float);
			fw.data.resize(tb + hb);
			memcpy(fw.data.data(), tokens, tb);
			memcpy(fw.data.data() + tb, res.hidden.data(), hb);
			send(lk.next, std::move(fw));
			return;
		}
		if (!final)		// a prompt's piece before the last: nothing for the head
			return;
		for (int h : lk.heads) {	// the head needs the last position only
			Msg fw = make_msg(MSG_FORWARD, seq, stepno, pos + T - 1, 1);
			fw.data.resize(sizeof(int32_t) + col * sizeof(float));
			memcpy(fw.data.data(), &tokens[T - 1], sizeof(int32_t));
			memcpy(fw.data.data() + sizeof(int32_t), res.hidden.data() + col * (T - 1), col * sizeof(float));
			send(h, std::move(fw));
		}
	}

	void end_seq(uint32_t seq)
	{
		auto it = seqs.find(seq);
		if (it != seqs.end() && it->second.st)
			r->forget(*it->second.st);
		seqs.erase(seq);
		summed.erase(seq);
		send_all(lk.followers, make_msg(MSG_END, seq, 0, 0, 0));	// they end it when node 0 says so
		if (lk.next >= 0)
			send(lk.next, make_msg(MSG_END, seq, 0, 0, 0));
	}

	// a partial result from another node of the group: (seq, pos, sync) -> by rank. With multicast
	// a part can come twice (sent again after a request) or after its sum: those are dropped.
	void keep_part(Msg &&msg)
	{
		const MsgHeader &h = msg.h;
		int32_t from, sync;
		if (msg.data.size() < 2 * sizeof(int32_t))
			die("node %d: a partial result of %zu bytes", id, msg.data.size());
		memcpy(&from, msg.data.data(), sizeof(from));
		memcpy(&sync, msg.data.data() + sizeof(from), sizeof(sync));
		if (from < 0 || from >= lk.P || from == lk.rank)
			die("node %d: a partial result from rank %d for sequence %u, sync %d", id, from, h.seq, sync);
		auto done = summed.find(h.seq);
		if (mtx && done != summed.end() && std::make_pair(h.pos, (uint32_t)sync) <= done->second)
			return;
		auto &v = parts[{ h.seq, h.pos, (uint32_t)sync }];
		v.resize(lk.P);
		if (!v[from].data.empty()) {
			if (mtx)
				return;
			die("node %d: a partial result from rank %d for sequence %u, sync %d, again", id, from, h.seq, sync);
		}
		v[from] = std::move(msg);
	}

	void handle(Msg &msg)
	{
		const MsgHeader &h = msg.h;
		switch (h.type) {
		case MSG_REQUEST: {
			if (!entry && !lk.follower)
				die("a request reached node %d", id);
			send_all(lk.followers, msg);	// group 0 computes it together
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
				trace_step(h.seq, h.step, t);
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
			if (++s.parts < lk.n_heads)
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
			if (!lk.followers.empty()) {	// the rest of group 0 steps with it, in node 0's order
				Msg st = make_msg(MSG_STEP, h.seq, s.generated, h.pos, 1);
				st.data.resize(sizeof(tok));
				memcpy(st.data.data(), &tok, sizeof(tok));
				send_all(lk.followers, st);
			}
			step(h.seq, s.generated, &tok, 1, nullptr);
			break;
		}
		case MSG_STEP: {	// split layers, group 0: node 0's next token for a sequence
			if (!lk.follower)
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
		case MSG_SHUTDOWN: {	// on along the nodes' order: node 0's followers, the next node, the head's
			std::vector<int> to = lk.followers;
			if (lk.next >= 0)
				to.push_back(lk.next);
			to.insert(to.end(), lk.heads.begin(), lk.heads.end());
			for (int t : to)
				if (t != id)
					send(t, make_msg(MSG_SHUTDOWN, 0, 0, 0, 0));
			shutting = true;
			break;
		}
		case MSG_PARTIAL:	// came before this node started that step
		case MSG_RESENT:
			keep_part(std::move(msg));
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
		const size_t first = mrx >= 0 ? 3 : 2;		// the first connection's
		if (mrx >= 0)
			fds.push_back({ mrx, POLLIN, 0 });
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
				if (i < first) {		// the multicast socket
					if (!read_datagram(mrx, msg) || msg.h.type != MSG_PARTIAL)
						continue;
				} else if (!read_msg(fds[i].fd, msg)) {	// the peer closed (the client's socket is its sender's to close)
					fds.erase(fds.begin() + i);
					i--;
					continue;
				}
				if (plan.pad_sw > 0)	// the slower machine reads it on another core: later, not busier
					sleep_ns((uint64_t)(plan.pad_sw * (thread_cpu_ns() - c0)));
				trace.add(EV_RECV, msg.h.seq, msg.h.step, msg.h.type, msg.h.sent_ns);
				if (msg.h.type == MSG_RESEND)
					resend(msg);
				else
					inbox.push(std::move(msg));
			}
		}
	}

	// send a partial result to the group by multicast, keeping a copy for MSG_RESEND
	void multicast(Msg &&pm)
	{
		{
			std::lock_guard<std::mutex> g(sent_mu);
			sent.push_back(pm);
			if (sent.size() > 16)
				sent.pop_front();
		}
		mtx->send(std::move(pm));
	}

	// the receiver thread: another node of the group asks for a partial result again; send it over
	// TCP if it went out already (else it is on its way, or not computed yet)
	void resend(const Msg &rq)
	{
		int32_t asker, sync;
		if (rq.data.size() != 2 * sizeof(int32_t))
			die("node %d: a resend request of %zu bytes", id, rq.data.size());
		memcpy(&asker, rq.data.data(), sizeof(asker));
		memcpy(&sync, rq.data.data() + sizeof(asker), sizeof(sync));
		std::lock_guard<std::mutex> g(sent_mu);
		for (const Msg &pm : sent) {
			int32_t s;
			memcpy(&s, pm.data.data() + sizeof(int32_t), sizeof(s));
			if (pm.h.seq == rq.h.seq && pm.h.pos == rq.h.pos && s == sync) {
				Msg again(pm);
				again.h.type = MSG_RESENT;
				out.at(asker)->send(std::move(again));
				return;
			}
		}
	}

	int run()
	{
		const NodeSpec &me = plan.nodes[id];
		trace.node = id;
		m.load(plan.model, me.part, true);
		stage = m.has_layers();
		lk = plan_links(plan, id, m.hp.n_layer, m.hp.n_vocab, stage, m.has_head);
		if ((entry || lk.follower) != m.has_embd)
			die("node %d: the entry node (split: group 0) must hold layer 0", id);
		if (plan.multicast_port && lk.P > 1) {
			const std::string grp = multicast_group(me.group);
			mrx = multicast_rx(grp, plan.multicast_port, me.ip);
			mtx = std::make_unique<Sender>();
			mtx->pad = plan.pad_sw;
			mtx->lossy = true;
			mtx->start(multicast_tx(grp, plan.multicast_port, me.ip), &trace);
		}
		be = ggml_backend_cpu_init();
		ggml_backend_cpu_set_n_threads(be, plan.threads);
		r = std::make_unique<Runner>(m, be);
		r->pad.ops = plan.pad_ops;
		r->pad.sw = plan.pad_sw;
		r->pad.bw = plan.pad_bw;	// GB/s = bytes per ns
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
		if (mtx) {
			mtx->stop();
			if (mtx->dropped)
				fprintf(stderr, "node %d: %lu multicast partial results not sent (asked for again over TCP)\n", id,
					(unsigned long)mtx->dropped);
		}
		if (mrx >= 0)
			close(mrx);
		close(lfd);
		fprintf(stderr, "node %d: done\n", id);
		return 0;
	}
};

void NetExchange::sum(int il, int k, std::vector<float> &part)
{
	const uint32_t sync = 2 * il + k;
	const auto key = std::make_tuple(seq, pos, sync);
	Msg pm = make_msg(MSG_PARTIAL, seq, stepno, pos, T);
	const int32_t head[2] = { n.lk.rank, (int32_t)sync };
	pm.data.resize(sizeof(head) + part.size() * sizeof(float));
	memcpy(pm.data.data(), head, sizeof(head));
	memcpy(pm.data.data() + sizeof(head), part.data(), part.size() * sizeof(float));
	const bool mc = n.mtx && sizeof(MsgHeader) + pm.data.size() <= MAX_DATAGRAM;
	if (mc)
		n.multicast(std::move(pm));
	else
		n.send_all(n.lk.peers, pm);
	auto missing = [&] {		// ranks whose part has not come
		std::vector<int> r;
		auto it = n.parts.find(key);
		for (int i = 0; i < n.lk.P; i++)
			if (i != n.lk.rank && (it == n.parts.end() || it->second[i].data.empty()))
				r.push_back(i);
		return r;
	};
	for (std::vector<int> miss = missing(); !miss.empty(); miss = missing()) {
		Msg msg;
		if (!n.inbox.pop_for(RESEND_NS, msg)) {
			if (mc)		// ask again, over TCP; a node's id is its group's first plus its rank
				for (int r : miss) {
					Msg rq = make_msg(MSG_RESEND, seq, stepno, pos, 0);
					const int32_t ask[2] = { n.id, (int32_t)sync };
					rq.data.assign((const char *)ask, (const char *)ask + sizeof(ask));
					n.send(n.id - n.lk.rank + r, std::move(rq));
				}
			continue;
		}
		if (msg.h.type == MSG_PARTIAL || msg.h.type == MSG_RESENT)
			n.keep_part(std::move(msg));
		else
			n.later.push_back(std::move(msg));
	}
	// the parts in rank order, the same on every node: this node's, and the others' in the messages
	std::vector<Msg> &v = n.parts[key];
	std::vector<const float *> p(n.lk.P);
	for (int r = 0; r < n.lk.P; r++) {
		if (r == n.lk.rank) {
			p[r] = part.data();
			continue;
		}
		const size_t len = (v[r].data.size() - 2 * sizeof(int32_t)) / sizeof(float);
		if (len != part.size())
			die("node %d: partial results of %zu and %zu values", n.id, len, part.size());
		p[r] = (const float *)(v[r].data.data() + 2 * sizeof(int32_t));
	}
	std::vector<float> s(p[0], p[0] + part.size());
	for (int r = 1; r < n.lk.P; r++)
		for (size_t i = 0; i < s.size(); i++)
			s[i] += p[r][i];
	part = std::move(s);
	n.parts.erase(key);
	n.summed[seq] = { pos, sync };
}

} // namespace

int run_node(const Plan &plan, int id)
{
	if (id < 0 || id >= (int)plan.nodes.size())
		die("node %d is not in the plan", id);
	Node n(plan, id);
	return n.run();
}
