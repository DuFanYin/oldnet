// The core's events and the round (R6).
#include "swarm/core2/core.h"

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
	io.log(buf);
}

Msg Core::msg(Kind k, uint32_t conv_, uint64_t round) const
{
	Msg m = make_msg((MsgType)k, conv_, 0, 0, 0);
	m.h.round = round;
	m.h.src = id;
	m.h.from = seat;
	m.h.inc = (uint16_t)inc;
	return m;
}

// small messages go as datagrams (they may be lost: whoever needs something asks again), large ones
// reliably
void Core::to(int n, Msg &&m, bool reliable)
{
	if (n == id || n < 0)
		return;
	m.h.bytes = (uint32_t)m.data.size();
	if (reliable || m.data.size() > 1200)
		io.send(n, std::move(m));
	else
		io.datagram(n, std::move(m));
}

// R1: with its memory empty, a node reads its home seat; nobody assigns it
void Core::start(uint64_t t, uint32_t incarnation, const std::set<int> &stored_)
{
	now = started = t;
	inc = incarnation;
	rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(id + 1) + inc;
	stores = stored_;
	seat = lay.home(id);
	ready = false;
	ver = inc << 20;
	epoch = 1;
	io.load(seat, -1, epoch);
}

// A conversation as this node has it; a greater round is taken (R6). A node that first hears of a
// conversation while ready starts from the empty state; one that is reading its share has none.
Conv &Core::conv(uint32_t id_, uint64_t round)
{
	auto it = convs.find(id_);
	if (it == convs.end()) {
		Conv &c = convs[id_];
		c.id = id_;
		c.round = round;
		c.has_state = ready;
		c.last_client = now;
		return c;
	}
	if (round > it->second.round)
		new_round(it->second, round);
	return it->second;
}

void Core::drop_state(Conv &c)
{
	if (c.has_state || c.computing)
		io.forget(c.id);
	c.gen++;
	c.has_state = false;
	c.computing = c.snapping = false;
	c.sync = -1;
	c.done = -1;
	c.n_past = 0;
	c.vals.clear();
	unblock(c);
	c.block.clear();
	c.snap_for.clear();
	c.far = false;
}

// what it waited for is no longer what it waits for
void Core::unblock(Conv &c)
{
	c.t_block = now;
	c.t_asked = 0;
	c.no.clear();
	c.stuck = c.wide = false;
	c.t_wide = 0;
}

// R6: the conversation is computed again from its start. Tokens are kept: a token does not
// depend on the round it was made in.
void Core::new_round(Conv &c, uint64_t round)
{
	drop_state(c);
	c.round = round;
	c.has_state = ready;
	c.top = -1;
}

void Core::message(uint64_t t, Msg &&m)
{
	now = t;
	const int src = m.h.src;
	if (!started || src < 0 || src == id)
		return;
	if (src < lay.N)
		dir[src].heard = now;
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
	Conv &c = conv(m.h.seq, m.h.round);
	if (src >= lay.N) {
		c.clients[src] = now;
		c.last_client = now;
	}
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
		tell(REC_POLL, { src }, m.h.step);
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
				it = convs.erase(it);
			} else
				++it;
		}
	}
	if (!ready)
		return;
	for (auto &[k, c] : convs)
		tick_conv(c);
}
