// The protocol's events and the attempt (R6).
#include "protocol/node.h"

#include <cstdarg>
#include <cstdio>

void NodeProtocol::logf(const char *fmt, ...)
{
	char buf[512];
	int k = snprintf(buf, sizeof(buf), "node %d: ", id);
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf + k, sizeof(buf) - k, fmt, ap);
	va_end(ap);
	net.log(buf);
}

Msg NodeProtocol::msg(Kind k, uint32_t req_id_, uint64_t attempt) const
{
	Msg m = make_msg((uint16_t)k, req_id_, 0, 0, 0);
	m.h.attempt = attempt;
	m.h.src = id;
	m.h.from = shard;
	// how long ago, in seconds and rounded up, a client's message about the request last got
	// to this node, itself or through others: only a client makes this newer
	auto it = requests.find(req_id_);
	if (it != requests.end())
		m.h.age = (uint16_t)std::min<uint64_t>(65535, (now - it->second.clients.last + 999999999ULL) / 1000000000ULL);
	return m;
}

// small messages go as datagrams (they may be lost: whoever needs something asks again), large ones
// reliably. Whatever leaves this node says it is from this node, one passed on too: the receiver
// answers a question through the node that passed it on (relay.cpp), and a runtime learns a
// client's address from the datagrams that say they are from it, and from what a node passes on from
// it, which carries the address (relayed_from; runtime/endpoint.cpp). It says too whether this node
// hears the receiver (the receiver's relay_due).
void NodeProtocol::to(int n, Msg &&m, bool reliable)
{
	if (n == id || n < 0)
		return;
	m.h.src = id;
	m.h.flags = (uint16_t)((m.h.flags & ~HEARD) | (hears(n) ? HEARD : 0));
	if (n < lay.N)
		directory.contact(n).sent_to(now);
	else if (auto it = client_contacts.find(n); it != client_contacts.end())
		it->second.sent_to(now);
	up.sent(now, m.data.size());
	// a K_RELAY of a datagram (a value's piece, to be passed on: relay_pieces) is one too, its header more
	const size_t most = (size_t)link.datagram_max + (m.h.type == K_RELAY ? sizeof(MsgHeader) : 0);
	if (reliable || m.data.size() > most)
		net.send(n, std::move(m));
	else
		net.datagram(n, std::move(m));
}

// The one node through which a large answer to endpoint n also goes, in pieces, across a one-way fault (relay_due_to):
// the first a question to n goes through (relays), in the order every asker asks in (protocol/order.h). -1: none
// there.
int NodeProtocol::relay_for(int n)
{
	const std::vector<int> v = relays(n, 1);
	return v.empty() ? -1 : v[0];
}

// endpoint n heard from directly within the last two poll periods
bool NodeProtocol::hears(int n) const
{
	if (n < lay.N)
		return directory[n].contact.hears(set, now);
	auto it = client_contacts.find(n);
	return it != client_contacts.end() && it->second.hears(set, now);
}

// R1: with its memory empty, a node loads its home shard; nobody assigns it
void NodeProtocol::start(uint64_t t, uint32_t incarnation_, const std::set<int> &stored_, const std::vector<CheckpointHeld> &checkpoints_)
{
	now = t;
	started = t;
	last_ran = t;
	stalled = 0;
	incarnation = incarnation_;
	rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(id + 1) + incarnation;
	stores = stored_;
	held_checkpoints(checkpoints_);
	shard = lay.home(id);
	ready = false;
	record_version = (uint64_t)incarnation << 32;
	told_older.assign(lay.N, 0);
	taken_from.assign(lay.N, 0);
	load_epoch = 1;
	cmp.load(shard, -1, load_epoch);
}

// A request as this node has it; a greater attempt is taken (R6). A node that first hears of a
// request while ready starts from the empty state (from a checkpoint, when the attempt starts from
// one); one that is loading its shard has none.
RequestState &NodeProtocol::request_state(uint32_t id_, uint64_t attempt)
{
	auto it = requests.find(id_);
	if (it == requests.end()) {
		RequestState &c = requests[id_];
		c.id = id_;
		c.attempt = attempt;
		c.t_attempt = now;
		c.heard.top = attempt_start(attempt);
		c.state.held = ready && c.heard.top < 0;
		c.clients.last = now;
		if (!c.state.held)
			from_checkpoint(c);	// C6
		return c;
	}
	if (attempt > it->second.attempt && !it->second.over)
		new_attempt(it->second, attempt);
	return it->second;
}

// The state goes, and what this node had of it. The head's values of no state (head_value) stay, the head's rows
// being computed given again (head_next), unless all goes: the request's attempt or this node's shard changes, or the
// request is over.
void NodeProtocol::drop_state(RequestState &c, bool all)
{
	if (c.state.held || c.computing.on || c.head.step != NO_STATE)
		cmp.forget(c.id);
	c.head.step = NO_STATE;
	c.state.version++;
	c.state.held = false;
	c.computing.on = c.transfer.snapping = false;
	c.checkpoints.taking = NO_STATE;	// the snapshot being taken, of the state that goes, comes to nothing
	c.computing.allreduce = -1;
	c.computing.allreduces_done = 0;
	c.heard.told_step = -1;
	c.heard.told_allreduces = 0;
	c.heard.made_by.clear();
	c.state.done = -1;
	c.state.n_past = 0;
	std::erase_if(c.kept.vals, [&](const auto &kv) { return all || !head_value(kv.first); });
	std::erase_if(c.kept.promised, [&](const auto &p) { return all || !head_value(p.first); });
	std::erase_if(c.kept.coming, [&](const auto &k) {	// a checkpoint is of no attempt (D1)
		return k.first.kind != V_CHECKPOINT && (all || !head_value(k.first));
	});
	unblock(c);
	c.wait.block.clear();
	c.transfer.asked_by.clear();
	c.kept.trimmed = NO_STATE;
	if (!all)
		head_next(c);
}

// what it waited for is no longer what it waits for
void NodeProtocol::unblock(RequestState &c)
{
	c.wait.t_block = now;
	c.wait.asked_made = false;
	c.wait.asked.clear();
	c.wait.no.clear();
	c.wait.said_has.clear();
	c.wait.t_no = 0;
	c.wait.stuck = c.wait.wide = false;
	c.wait.t_wide = 0;
	std::erase_if(c.wait.from, [&](const auto &f) { return !c.kept.coming.count(f.first); });	// pulled, still coming
	c.wait.pulled_at.clear();
	c.wait.coming_until.clear();
	c.wait.value_from.clear();
	std::erase_if(c.wait.last_in, [&](const auto &e) { return now - e.second >= ms_ns(set.quiet_ms); });
}

// R6: the request is computed again from the attempt's start: the empty state, or the checkpoint of
// the attempt's start step. Tokens are kept: a token does not depend on the attempt it was made in.
// A client has every token of the request (POLL_DONE): its state, values and checkpoints go, its tokens stay (other
// clients of it may pull them) until it expires (Settings::expire_s), and nothing more is done for it
void NodeProtocol::over(RequestState &c)
{
	logf("request %u is over: its client has every token", c.id);
	drop_state(c, true);
	drop_checkpoints(c.id, INT32_MAX);	// C4: a request's, once its client has every token
	c.kept.push_to.clear();
	c.over = true;
}

void NodeProtocol::new_attempt(RequestState &c, uint64_t attempt)
{
	drop_state(c, true);
	c.attempt = attempt;
	c.t_attempt = now;
	c.lag = RequestState::Lag{};
	c.heard.top = attempt_start(attempt);	// the last stage is there: the attempt starts after it
	c.checkpoints.common = c.checkpoints.below = attempt_start(attempt);	// C3: the common checkpoint belongs to an attempt
	c.checkpoints.told.clear();
	c.checkpoints.dead.clear();
	c.checkpoints.out = c.checkpoints.push = NO_STATE;	// C1: this attempt's checkpoints go out from the first
	c.checkpoints.push_left.clear();
	c.transfer.given.clear();	// a state given in the attempt before is of no use (D3); one asked for starts over
	c.transfer.tried.clear();
	c.transfer.gap = 0;
	c.transfer.from = -1;
	c.transfer.until = 0;
	c.state.held = ready && c.heard.top < 0;
	if (!c.state.held)
		from_checkpoint(c);	// C6
}

// A node that has not run for two poll periods (stopped, or its machine busy elsewhere) handles then what
// waited for it, as if it had just come. For gone_ms it tells no client that it heard from a node (HeardOf):
// how long ago it did, it cannot tell
void NodeProtocol::ran(uint64_t t)
{
	if (last_ran && t - last_ran > 2 * ms_ns(set.poll_ms))
		stalled = t;
	last_ran = t;
}

void NodeProtocol::message(uint64_t t, Msg &&m)
{
	now = t;
	const int src = m.h.src;
	if (!started || src < 0 || src == id)
		return;
	ran(t);
	const bool heard_you = (m.h.flags & HEARD) != 0;
	m.h.flags &= (uint16_t)~HEARD;
	if (src < lay.N)
		directory.contact(src).heard_from(now, via < 0, heard_you, via);
	else
		client_contacts[src].heard_from(now, via < 0, heard_you, via);
	if (m.h.type == K_VALUE || m.h.type == K_CHECKPOINT || (m.h.type == K_STATE && !m.data.empty()))	// a value, a
		down.came(now);	// checkpoint or a whole state, or a piece of one: this node's link is not quiet (R4)
	switch ((Kind)m.h.type) {
	case K_RECORD:
		record_msg(m);
		return;
	case K_ASSIGN:
		assign_msg(m);
		return;
	case K_RELAY:
		relay_msg(std::move(m));
		return;
	default:
		break;
	}
	// A request lives on a node while a client's message reached it, itself or through other
	// nodes, within Settings::expire_s. Nodes pass that age on; they cannot make it newer.
	uint64_t seen = now;
	if (src < lay.N) {
		const uint64_t age = (uint64_t)m.h.age * 1000000000ULL;
		if (age >= s_ns(set.expire_s))
			return;
		seen = age > now ? 0 : now - age;
	}
	const bool known = requests.count(m.h.req_id) != 0;
	RequestState &c = request_state(m.h.req_id, m.h.attempt);
	if (c.over && m.h.type != K_POLL && m.h.type != K_PULL)	// over: a pull is answered (its tokens), nothing else
		return;
	c.clients.last = known ? std::max(c.clients.last, seen) : seen;
	if (src >= lay.N)
		c.clients.heard[src] = now;
	switch ((Kind)m.h.type) {
	case K_REQUEST:
		request_in(c, m);
		break;
	case K_VALUE:
		value_in(c, std::move(m));
		break;
	case K_PULL:
		pull_msg(c, m);
		break;
	case K_POLL: {
		if ((m.h.flags & POLL_DONE) && !c.over)
			over(c);
		PollData p;	// the nodes the client asks of (Settings::ask_neighbours); its shard's holders (C2)
		if (!unpack_poll(m.data, p))
			p = PollData{};
		if (!c.over) {
			common_heard(c, m.h.attempt, (int32_t)m.h.pos, m.h.aux);	// C3: the client's common checkpoint
			if (m.h.attempt == c.attempt && m.h.aux2)	// C6's bound: the last stage's step the client knows
				c.heard.top = std::max(c.heard.top, (int32_t)m.h.aux2 - 1);
			if (m.h.attempt == c.attempt && !p.holders.empty()) {
				c.checkpoints.told.clear();
				for (const auto &[st, x] : p.holders)
					if (x >= 0 && x < lay.N)
						c.checkpoints.told[st].push_back(x);
			}
		}
		tell(REC_POLL, { src }, m.h.step, c.id, p.about);
		break;
	}
	case K_CHECKPOINT:
		checkpoint_msg(c, m);
		break;
	case K_STATE_REQ:
		state_req_msg(c, m);
		break;
	case K_STATE:
		state_msg(c, m);
		break;
	default:
		break;
	}
}

void NodeProtocol::tick(uint64_t t)
{
	now = t;
	if (!started)
		return;
	ran(t);
	if (now - last_said >= ms_ns(set.poll_ms)) {	// R5, every poll period
		last_said = now;
		tell(REC_PERIODIC, directory.neighbours(shard));
		for (auto &[k, c] : requests)	// a node caught up: its record has said so now
			if (c.lag.caught)
				c.lag = RequestState::Lag{};
		versions_due();
		// a request no client asked about for a long time goes, its checkpoints with it (C4)
		for (auto it = requests.begin(); it != requests.end();) {
			if (now - it->second.clients.last > s_ns(set.expire_s)) {
				drop_state(it->second, true);
				drop_checkpoints(it->first, INT32_MAX);
				it = requests.erase(it);
			} else
				++it;
		}
		expire_checkpoints();	// C4: of requests not known here
		std::erase_if(client_contacts, [&](const auto &e) { return now - e.second.heard > s_ns(set.expire_s); });
	}
	if (load_again && now >= *load_again) {	// R1: its home shard, which could not be loaded
		load_again.reset();
		logf("loads shard %d again", shard);
		load_epoch++;
		cmp.load(shard, -1, load_epoch);
	}
	due = 0;
	pace();	// D3: what waits for its link up (checkpoints.cpp), when nothing wakes it for that
	bulk_tick();	// ... and what comes to it in pieces, at its pace
	if (ready) {
		if (set.n_pre > 0 && lay.stage(shard) == 0)
			give_back();
		for (auto &[k, c] : requests)
			if (!c.over)
				tick_request(c);
	}
	wake_for_due();
}

// time t has come; if not, it is noted: the node is woken at the earliest time noted (wake_for_due)
bool NodeProtocol::reached(uint64_t t) const
{
	if (now >= t)
		return true;
	if (!due || t < due)
		due = t;
	return false;
}

// woken at the earliest time a decision waits for (Net::wake_at: woken), unless it is to be woken before
void NodeProtocol::wake_for_due()
{
	if (due && (wake_due <= now || due < wake_due)) {
		wake_due = due;
		net.wake_at(due);
	}
}
