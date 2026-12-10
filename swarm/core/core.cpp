// The core's events and the round (R6).
#include "swarm/core/core.h"

#include <cstdarg>
#include <cstdio>

void Core::logf(const char *fmt, ...)
{
	char buf[512];
	int k = snprintf(buf, sizeof(buf), "node %d: ", id);
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf + k, sizeof(buf) - k, fmt, ap);
	va_end(ap);
	net.log(buf);
}

Msg Core::msg(Kind k, uint32_t conv_, uint64_t round) const
{
	Msg m = make_msg((uint16_t)k, conv_, 0, 0, 0);
	m.h.round = round;
	m.h.src = id;
	m.h.from = seat;
	// how long ago, in seconds and rounded up, a client's message about the conversation last got
	// to this node, itself or through others: only a client makes this newer
	auto it = convs.find(conv_);
	if (it != convs.end())
		m.h.age = (uint16_t)std::min<uint64_t>(65535, (now - it->second.last_client + 999999999ULL) / 1000000000ULL);
	return m;
}

// small messages go as datagrams (they may be lost: whoever needs something asks again), large ones
// reliably. Whatever leaves this node says it is from this node, one passed on too: the receiver
// answers a question through the node that passed it on (relay.cpp), and a runtime learns a
// client's address from the datagrams that say they are from it (runtime/endpoint.cpp).
void Core::to(int n, Msg &&m, bool reliable)
{
	if (n == id || n < 0)
		return;
	m.h.src = id;
	on_link(m.data.size());
	if (reliable || m.data.size() > (size_t)set.datagram_max)
		net.send(n, std::move(m));
	else
		net.datagram(n, std::move(m));
}

// R1: with its memory empty, a node reads its home seat; nobody assigns it
void Core::start(uint64_t t, uint32_t incarnation, const std::set<int> &stored_, const std::vector<SaveHeld> &saved_)
{
	now = started = t;
	inc = incarnation;
	rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(id + 1) + inc;
	stores = stored_;
	for (const SaveHeld &s : saved_)
		saves[s.conv][{ s.seat, s.step }] = s.t;
	seat = lay.home(id);
	ready = false;
	ver = inc << 20;
	epoch = 1;
	cmp.load(seat, -1, epoch);
}

// A conversation as this node has it; a greater round is taken (R6). A node that first hears of a
// conversation while ready starts from the empty state (from a save, when the round starts from
// one: M45); one that is reading its share has none.
Conv &Core::conv(uint32_t id_, uint64_t round)
{
	auto it = convs.find(id_);
	if (it == convs.end()) {
		Conv &c = convs[id_];
		c.id = id_;
		c.round = round;
		c.top = round_start(round);
		c.has_state = ready && c.top < 0;
		c.last_client = now;
		if (!c.has_state)
			from_save(c);
		return c;
	}
	if (round > it->second.round)
		new_round(it->second, round);
	return it->second;
}

void Core::drop_state(Conv &c)
{
	if (c.has_state || c.computing)
		cmp.forget(c.id);
	c.gen++;
	c.has_state = false;
	c.computing = c.snapping = false;
	c.sync = -1;
	c.nsync = 0;
	c.told_step = -1;
	c.told_syncs = 0;
	c.done = -1;
	c.n_past = 0;
	c.vals.clear();
	unblock(c);
	c.block.clear();
	c.snap_for.clear();
	c.trimmed = NO_STATE;
}

// what it waited for is no longer what it waits for
void Core::unblock(Conv &c)
{
	c.t_block = now;
	c.t_asked = 0;
	c.gap = 0;
	c.no.clear();
	c.stuck = c.wide = false;
	c.t_wide = 0;
}

// R6: the conversation is computed again from the round's start: the empty state, or the save of
// the round's start step (M45). Tokens are kept: a token does not depend on the round it was made in.
void Core::new_round(Conv &c, uint64_t round)
{
	drop_state(c);
	c.round = round;
	c.top = round_start(round);	// the last group is there: the round starts after it
	c.common = round_start(round);	// M48: the common save belongs to a round
	c.has_state = ready && c.top < 0;
	if (!c.has_state)
		from_save(c);
}

void Core::message(uint64_t t, Msg &&m)
{
	now = t;
	const int src = m.h.src;
	if (!started || src < 0 || src == id)
		return;
	if (src < lay.N)
		dir[src].heard = now;
	if (src < lay.N && via < 0)
		dir[src].direct = now;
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
	// A conversation lives on a node while a client's message reached it, itself or through other
	// nodes, within Settings::expire_s. Nodes pass that age on; they cannot make it newer.
	uint64_t seen = now;
	if (src < lay.N) {
		const uint64_t age = (uint64_t)m.h.age * 1000000000ULL;
		if (age >= (uint64_t)(set.expire_s * 1e9))
			return;
		seen = age > now ? 0 : now - age;
	}
	const bool known = convs.count(m.h.seq) != 0;
	Conv &c = conv(m.h.seq, m.h.round);
	c.last_client = known ? std::max(c.last_client, seen) : seen;
	if (src >= lay.N)
		c.clients[src] = now;
	switch ((Kind)m.h.type) {
	case K_REQUEST:
		request_in(c, m);
		break;
	case K_VALUE:
		value_in(c, m);
		break;
	case K_ASK:
		ask_msg(c, m);
		break;
	case K_POLL:
		// the client's common save (M45): the saves older than the greatest one heard in this round
		// go (M48: a poll of an older round is late, its common save is not this round's)
		if (m.h.round == c.round && (int32_t)m.h.pos > c.common) {
			c.common = (int32_t)m.h.pos;
			drop_saves(c.id, c.common);
		}
		tell(REC_POLL, { src }, m.h.step);
		break;
	case K_SAVE:
		save_msg(c, m);
		break;
	case K_SNAPREQ:
		snapreq_msg(c, m);
		break;
	case K_SNAPSHOT:
		snapshot_msg(c, m);
		break;
	default:
		break;
	}
}

void Core::tick(uint64_t t)
{
	now = t;
	if (!started)
		return;
	if (now - last_said >= lay.ns(set.ask_ms)) {	// R5, every ask period
		last_said = now;
		tell(REC_PERIODIC, neighbours(seat));
		versions_due();
		// a conversation no client asked about for a long time goes
		for (auto it = convs.begin(); it != convs.end();) {
			if (now - it->second.last_client > (uint64_t)(set.expire_s * 1e9)) {
				drop_state(it->second);
				drop_saves(it->first, INT32_MAX);
				it = convs.erase(it);
			} else
				++it;
		}
		expire_saves();
	}
	if (!ready)
		return;
	if (set.n_pre > 0 && lay.group(seat) == 0)
		give_back();
	for (auto &[k, c] : convs)
		tick_conv(c);
}
