// A node of a run (docs/system.md, docs/survival.md): the main loop and the work it does every
// half beat (tick), the two tables messages go through (control: the survival machinery's, also
// while a step waits for partial sums; handle: the data's), the receiver thread, sending (to a node,
// to a seat's primary, kept for a new primary), the seat this node holds and becoming or ceasing to
// be its primary. What each kind of work does is in a file of its own:
//
//   node/steps.cpp          a seat's sequences and steps: admitting messages (the epoch), computing,
//                           the outputs, the copies following their primary
//   node/sync.cpp           split layers' partial sums: sent, kept, asked for again, summed
//   node/owner.cpp          the owner (seat 0's primary) and its client: requests, tokens, computing a
//                           sequence again, a new owner resuming, the watchdog
//   node/shared.h           what the node's threads share, each with its own lock
//   control/membership.cpp  a seat's entry: voted on, announced, adopted; anti-entropy
//   control/failover.cpp    heartbeats, suspicion and probes; taking over, dropping a copy, claiming a
//                           lost seat; fencing and incarnations
//   control/repair.cpp      repairs in the background: hot copies added, stored shares copied again, a
//                           primary moved back to its group's access switch
#include "swarm/node/node.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstring>

#include "ggml-cpu.h"
#include "model/util.h"
#include "swarm/node/node_impl.h"

// ---------------------------------------------------------------- sending

void Node::send(int to, Msg &&msg)
{
	if (msg.h.src < 0) {
		msg.h.src = id;
		msg.h.inc = inc;
	}
	if (msg.h.from < 0 && seat >= 0) {
		msg.h.from = seat;
		msg.h.gen = view.seat[seat].gen;
	}
	if (to == id) {
		inbox.push(std::move(msg), true);	// to itself (a single node is its own ring)
		return;
	}
	if (to >= 0)
		peers.send(to, std::move(msg), inc);
}

void Node::send_seat(int q, Msg &&msg)
{
	msg.h.to = q;
	const int p = view.seat[q].primary();
	if (p >= 0 && !view.dead(p))
		send(p, std::move(msg));	// else it waits in kept, if it is kept, for the next primary
}

// to seat q's primary, and kept: a new primary of q gets the last KEEP_STEPS again (apply_view)
void Node::send_kept(int q, const Msg &msg)
{
	if (!survival) {		// nothing to send a new primary again
		send_seat(q, Msg(msg));
		return;
	}
	std::deque<Msg> &d = kept[{ q, msg.h.seq }];
	d.push_back(msg);
	d.back().h.to = q;
	while (d.size() > KEEP_STEPS)
		d.pop_front();
	send_seat(q, Msg(msg));
}

// a message for a seat this node does not do the work of: on to the seat's primary (the sender's
// view was old), and the sender told the seat's entry
void Node::pass_on(const Msg &msg)
{
	const int q = msg.h.to, p = q >= 0 ? view.seat[q].primary() : -1;
	if (p >= 0 && p != id && !view.dead(p))
		send(p, Msg(msg));
	if (msg.h.src >= 0 && msg.h.src != id && q >= 0)
		correct(msg.h.src, q);
}

// ---------------------------------------------------------------- the two tables

void Node::dispatch(Msg &msg)
{
	if (control(msg))
		return;
	handle(msg);
}

// The survival machinery's messages, whatever the node is doing (also while a step waits for
// partial sums: NetExchange::sum calls this): true if msg was one of them, or is dropped. Every
// message's sender is checked first (failover.cpp, Node::incarnation).
bool Node::control(Msg &msg)
{
	if (!incarnation(msg))
		return true;
	switch (msg.h.type) {
	case MSG_VIEW: {
		int q;
		Entry e;
		if (unpack_entry(msg.data, q, e) && q >= 0 && q < view.S)
			apply_view(q, e);
		return true;
	}
	case MSG_FENCE: {
		int32_t whom = (int32_t)inc;
		if (msg.data.size() >= sizeof(whom))
			memcpy(&whom, msg.data.data(), sizeof(whom));
		if ((uint32_t)whom >= inc)
			fence("told by another node");
		return true;
	}
	case MSG_DOWN: {
		int32_t who;
		memcpy(&who, msg.data.data(), sizeof(who));
		node_down(who);
		return true;
	}
	case MSG_LOST: {
		int32_t w[2];
		memcpy(w, msg.data.data(), sizeof(w));
		if (w[0] >= 0 && w[0] < view.S)
			lost(w[0], (uint32_t)w[1]);
		return true;
	}
	case MSG_RESET:
		reset(msg);
		return true;
	case MSG_RESTART:
		restart_msg(msg);
		return true;
	case MSG_LEAVE:
	case MSG_DONATE:
	case MSG_JOIN:
		if (exch_seq) {			// changes and snapshots between steps
			later.push_back(std::move(msg));
			return true;
		}
		if (msg.h.type == MSG_LEAVE)
			leave(msg);
		else if (msg.h.type == MSG_DONATE)
			donate(msg);
		else
			join(msg);
		return true;
	case MSG_STORE:
	case MSG_STORED:
		store_msg(msg);
		return true;
	case MSG_BEAT:
	case MSG_KEEPALIVE:
	case MSG_HERE:
	case MSG_RESEND:		// answered by the receiver thread; here only for the sender's check
	case MSG_REVIVE:		// the sender's check took it in
		return true;
	default:
		return false;
	}
}

// the data's messages: a seat's that is not this node's, or that only its primary takes, go on to
// the primary this node knows (pass_on)
void Node::handle(Msg &msg)
{
	const MsgHeader &h = msg.h;
	const bool mine = h.to < 0 || h.to == seat;
	switch (h.type) {
	case MSG_REQUEST:
		request(msg);
		break;
	case MSG_RESUME:
		client_resume(msg);
		break;
	case MSG_FORWARD:
	case MSG_PREFILL:
	case MSG_STEP:
		if (!mine || !is_primary())
			pass_on(msg);
		else
			compute_input(msg);
		break;
	case MSG_TOKEN:
		if (!is_owner())
			pass_on(msg);
		else
			token(msg);
		break;
	case MSG_END:
		end_msg(msg);
		break;
	case MSG_STATE:
		if (mine && !is_primary())
			follow(std::move(msg));
		break;
	case MSG_SNAPSHOT:
		join(msg);
		break;
	case MSG_PARTIAL:
	case MSG_RESENT:
		if (is_primary())
			keep_part(std::move(msg));
		break;
	case MSG_SHUTDOWN:
		shutdown(msg);
		break;
	default:
		break;
	}
}

// the client's shutdown, through the owner, then as MSG_END to every node (and the idle ones)
void Node::shutdown(Msg &msg)
{
	if (msg.h.flags == 1) {		// from the client: the owner ends the run
		if (!is_owner()) {
			msg.h.to = 0;
			pass_on(msg);
			return;
		}
		msg.h.flags = 0;
	}
	if (is_primary()) {
		Msg sd = make_msg(MSG_SHUTDOWN, 0, 0, 0, 0);
		edges(sd);
		if (seat == 0)
			for (int n = 0; n < view.N; n++)
				if (n != id && view.where[n] < 0 && !view.dead(n))
					send(n, make_msg(MSG_SHUTDOWN, 0, 0, 0, 0));
	}
	shutting = true;
}

// ---------------------------------------------------------------- the receiver thread

// one message back on a connection made to ask (a probe, a vote), which then closes
void Node::answer(int c, const Msg &a)
{
	std::vector<char> w(sizeof(a.h) + a.data.size());
	memcpy(w.data(), &a.h, sizeof(a.h));
	memcpy(w.data() + sizeof(a.h), a.data.data(), a.data.size());
	if (write(c, w.data(), w.size()) != (ssize_t)w.size()) {}
	close(c);
}

// Accepts connections and reads whole messages as they arrive (the trace records when), for the
// main thread to take from the inbox; answers probes, votes and requests for a partial sum again
// itself (a primary deep in a step still answers at once); returns when woken.
void Node::receive(int lfd, int wake_fd)
{
	prctl(PR_SET_TIMERSLACK, 1UL);	// waits of microseconds (pad), not the default 50 us more
	std::vector<pollfd> fds = { { lfd, POLLIN, 0 }, { wake_fd, POLLIN, 0 } };
	if (mrx >= 0)
		fds.push_back({ mrx, POLLIN, 0 });
	if (beats.rx >= 0)
		fds.push_back({ beats.rx, POLLIN, 0 });
	const size_t first = fds.size();	// the first connection's
	std::map<int, int> from;		// a connection's fd -> the node it comes from
	std::set<int> leaving;			// ... that said bye
	for (;;) {
		if (poll(fds.data(), fds.size(), -1) < 0) {
			if (errno == EINTR)
				continue;
			die("poll: %s", strerror(errno));
		}
		if (fds[1].revents)
			return;
		for (size_t i = 0; i < fds.size(); i++) {
			if (i == 1 || !(fds[i].revents & (POLLIN | POLLHUP | POLLERR)))
				continue;
			const int fd = fds[i].fd;
			if (i == 0) {
				int c = accept_one(lfd);
				Msg hello;
				if (!read_msg(c, hello) || hello.h.type != MSG_HELLO) {
					close(c);
					continue;
				}
				if (hello.h.step == ROLE_PROBE) {		// is it there? (failover.cpp)
					answer(c, probe_answer(hello));
					continue;
				}
				if (hello.h.step == ROLE_PREPARE || hello.h.step == ROLE_ACCEPT) {	// membership.cpp
					answer(c, vote_answer(hello));
					continue;
				}
				if (hello.h.step == ROLE_UPSTREAM)
					from[c] = hello.h.pos;
				fds.push_back({ c, POLLIN, 0 });
				continue;
			}
			Msg msg;
			const uint64_t c0 = thread_cpu_ns();
			if (i < first) {		// the multicast socket, the heartbeats'
				if (!read_datagram(fd, msg))
					continue;
				if (fd == beats.rx) {
					if (msg.h.type == MSG_BEAT) {
						beats.heard(msg.h.pos, msg.h.from, msg.h.gen);
						// the main thread sees it too (Node::control): a node a view change called
						// dead, back from a cut, is told to stop; one only believed dead here is not
						msg.h.src = msg.h.pos;
						inbox.push(std::move(msg));
					} else if (msg.h.type == MSG_VIEW)	// a primary's entry (anti-entropy)
						inbox.push(std::move(msg));
					continue;
				}
				if (msg.h.type != MSG_PARTIAL || standby_rx)
					continue;
			} else if (!read_msg(fd, msg)) {	// the peer closed
				auto f = from.find(fd);
				if (f != from.end() && !leaving.count(fd)) {	// without a bye: it may be gone
					Msg d = make_msg(MSG_DOWN, 0, 0, 0, 0);
					const int32_t who = f->second;
					d.data.assign((const char *)&who, (const char *)&who + sizeof(who));
					inbox.push(std::move(d));
				}
				close(fd);
				from.erase(fd);
				leaving.erase(fd);
				fds.erase(fds.begin() + i);
				i--;
				continue;
			}
			if (msg.h.type == MSG_BYE) {
				leaving.insert(fd);
				continue;
			}
			if (plan.pad_sw > 0)	// the slower machine reads it on another core: later, not busier
				sleep_ns((uint64_t)(plan.pad_sw * (thread_cpu_ns() - c0)));
			trace.add(EV_RECV, msg.h.seq, msg.h.step, msg.h.type, msg.h.sent_ns);
			if (msg.h.type == MSG_RESEND) {
				resend(msg);
				msg.data.clear();	// and the main thread sees the asker is there (Node::control)
			}
			inbox.push(std::move(msg));
		}
	}
}

// ---------------------------------------------------------------- the seat

void Node::links()
{
	lk = plan_links(plan, seat, m.hp.n_layer, m.hp.n_vocab, m.has_layers(), m.has_head);
}

// this node takes seat q's share: the old one's memory back first, then q's weights from storage
// (no faster than plan.storage_mbs); its sequences' state goes
void Node::load_seat(int q)
{
	const uint64_t t0 = now_ns();
	const bool again = r != nullptr;
	if (again) {
		for (auto &[s, sq] : seqs)
			if (sq.st)
				r->forget(*sq.st);
		seqs.clear();
		parts.clear();
		summed.clear();
		kept.clear();
		later.clear();
		r.reset();
		set_multicast(false);
		m.~Model();
		new (&m) Model();
	}
	m.load(plan.model, plan.nodes[q].part, true);
	if (again && plan.storage_mbs > 0) {	// not the first load: from the device's storage
		const uint64_t want = (uint64_t)(m.w.bytes / (plan.storage_mbs * 1e6) * 1e9), took = now_ns() - t0;
		if (want > took)
			sleep_ns(want - took);
	}
	seat = q;
	links();
	r = std::make_unique<Runner>(m, be);
	r->pad.ops = plan.pad_ops;
	r->pad.sw = plan.pad_sw;
	r->pad.bw = plan.pad_bw;	// GB/s = bytes per ns
	r->record = survival;
	set_multicast(false);
	trace.add(EV_LOAD, 0, 0, (uint32_t)q, now_ns() - t0, t0);
}

// this node is its seat's primary from now on. handover: its primary gave it the seat between two
// steps (or the start): its last step is applied; else (took over) the step waiting is dropped and
// computed again from what the others send it again
void Node::become_primary(bool handover)
{
	standby_rx = false;
	for (auto &[s, sq] : seqs) {
		if (handover && sq.has_pending)
			replay(sq, sq.pending);
		sq.has_pending = false;
	}
	set_multicast(true);
	if (!handover)
		catching = 2;
	trace.add(EV_TAKEOVER, 0, 0, (uint32_t)seat, (uint64_t)-1, now_ns());
	fprintf(stderr, "node %d: primary of seat %d gen %u\n", id, seat, view.seat[seat].gen);
	if (seat == 0 && started)
		new_owner();
}

void Node::stop_primary()
{
	standby_rx = true;
	set_multicast(false);
	fprintf(stderr, "node %d: no longer primary of seat %d\n", id, seat);
}

// ---------------------------------------------------------------- the main loop

// the survival machinery's work, at most every half beat: between messages, and while a step waits
// for partial sums (in_step: only what does not change the seat or the sequences)
void Node::tick(bool in_step)
{
	if (!survival)
		return;
	const uint64_t now = now_ns();
	if (now - last_tick < beat_ns() / 2)
		return;
	last_tick = now;
	started = true;
	if (to_fence)
		return;			// the main loop fences first
	while (!want_pull.empty()) {
		const auto [q, n] = *want_pull.begin();
		want_pull.erase(want_pull.begin());
		pull(q, n);
	}
	for (const auto &[q, gen] : beats.gens())	// a seat's newer entry seen in a heartbeat
		if (q >= 0 && q < view.S && gen > view.seat[q].gen)
			for (int n : view.seat[q].members)
				if (n != id && !view.dead(n)) {
					pull(q, n);
					break;
				}
	watch_members();
	if (in_step) {
		if (!waiting.empty() && now - waiting_since > WAIT_BEATS * beat_ns()) {
			watch_wait(waiting);
			waiting_since = now;
		}
		return;
	}
	watch_voters();
	anti_entropy();
	if (loaded_pending >= 0 && now - loaded_tried > RETRY_BEATS * beat_ns())
		loaded(loaded_pending);
	watch_inputs();
	watchdog();
	join_timeout();
	for (auto it = claim_at.begin(); it != claim_at.end();) {
		if (now < it->second) {
			++it;
			continue;
		}
		const int q = it->first;
		++it;
		claim(q);
	}
	for (auto it = joining.begin(); it != joining.end();)
		it = now - it->second > JOIN_BEATS * beat_ns() ? joining.erase(it) : std::next(it);
	for (auto it = store_wait.begin(); it != store_wait.end();)
		it = now - it->second > JOIN_BEATS * beat_ns() ? store_wait.erase(it) : std::next(it);
	if (now - last_repair > REPAIR_BEATS * beat_ns()) {
		last_repair = now;
		rebalance();
		store_check();
		if (now - last_move > REPAIR_BEATS * beat_ns()) {
			last_move = now;
			move_back();
		}
	}
}

int Node::run()
{
	const NodeSpec &me = plan.nodes[id];
	trace.node = id;
	survival = plan.copies > 1 || plan.store > 1;
	view.init(plan);
	votes.assign(view.S, Vote{});
	std::vector<Addr> addrs;
	for (const NodeSpec &n : plan.nodes)
		addrs.emplace_back(n.ip, n.port);
	peers.init(id, addrs, CONNECT_BEATS * beat_ns(), plan.pad_sw, &trace);
	be = ggml_backend_cpu_init();
	ggml_backend_cpu_set_n_threads(be, plan.threads);
	load_seat(view.where[id]);
	if ((seat == 0 || lk.follower) != m.has_embd)
		die("node %d: the owner's seat (split: group 0) must hold layer 0", id);
	std::string what = m.has_layers() ? strf("layers %d-%d", m.first, m.last) : std::string("");
	if (m.has_head)
		what += strf("%shead rows %lld-%lld", m.has_layers() ? ", " : "", (long long)m.head_lo, (long long)m.head_hi);
	fprintf(stderr, "node %d: seat %d (%s), %.2f GiB (%.2f repacked, %.2f private)\n", id, seat, what.c_str(),
		m.w.bytes / 1073741824.0, m.w.repacked / 1073741824.0, m.w.priv / 1073741824.0);
	if (survival)
		beats.open(me.ip, me.port);
	const int lfd = listen_on(me.ip, me.port);
	int wake[2];
	if (pipe2(wake, O_CLOEXEC) != 0)
		die("pipe: %s", strerror(errno));
	if (is_primary())
		become_primary(true);
	else
		standby_rx = true;
	update_beats();
	std::thread rx([&] { receive(lfd, wake[0]); });
	printf("ready\n");
	fflush(stdout);
	if (survival)		// every KEEPALIVE_BEATS, the owner to its client
		beats.start(id, beat_ns(), KEEPALIVE_BEATS, [this] {
			Msg k = make_msg(MSG_KEEPALIVE, 0, 0, id, 0);
			k.h.src = id;
			client.push(std::move(k));
		});

	while (!shutting) {
		Msg msg;
		if (!later.empty()) {
			msg = std::move(later.front());
			later.pop_front();
		} else if (!inbox.pop_for(beat_ns(), msg)) {
			tick(false);
			if (to_fence)
				do_fence();
			continue;
		}
		dispatch(msg);
		if (to_fence)
			do_fence();
		tick(false);
		if (to_fence)
			do_fence();
		while (!restart.empty()) {
			const uint32_t s = *restart.begin();
			restart.erase(restart.begin());
			restart_seq(s);
		}
	}
	beats.stop();
	if (write(wake[1], "x", 1) != 1)
		die("cannot wake the receiver");
	rx.join();
	close(wake[0]);
	close(wake[1]);
	if (!plan.trace_dir.empty())
		trace.write(strf("%s/node%d.trace", plan.trace_dir.c_str(), id));
	peers.bye();
	client.stop();
	if (mtx) {
		mtx->stop();
		if (mtx->dropped)
			fprintf(stderr, "node %d: %lu multicast partial results not sent (asked for again over TCP)\n", id,
				(unsigned long)mtx->dropped);
	}
	if (mrx >= 0)
		close(mrx);
	beats.close();
	close(lfd);
	if (r)
		fprintf(stderr, "node %d: %s\n", id, r->memory().c_str());
	fprintf(stderr, "node %d: done\n", id);
	return 0;
}

int run_node(const Plan &plan, int id)
{
	if (id < 0 || id >= (int)plan.nodes.size())
		die("node %d is not in the plan", id);
	signal(SIGPIPE, SIG_IGN);	// a write to a node that is gone fails, it does not end this one
	Node n(plan, id);
	return n.run();
}
