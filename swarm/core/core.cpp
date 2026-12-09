// A node's events in, dispatched to its two parts (core.h): control messages to Membership, data
// messages to Data; the compute side's reports, if of the current epoch, to Data; sending.
#include "swarm/core/core.h"

#include <cstdarg>
#include <cstdio>

void Core::start(uint64_t t)
{
	now = started = t;
	share = lay.start[id];
	d.client_there();
	m.start();
}

void Core::message(uint64_t t, Msg &&msg)
{
	now = t;
	receive(std::move(msg));
	drain();
}

// the messages this node sent itself while handling an event
void Core::drain()
{
	while (!selfq.empty()) {
		Msg x = std::move(selfq.front());
		selfq.pop_front();
		receive(std::move(x));
	}
}

void Core::receive(Msg &&msg)
{
	m.heard(msg);
	if (msg.h.src >= lay.N)		// the client's: it is there
		d.client_there();
	switch (msg.h.type) {
	case MSG_KEEPALIVE:
	case MSG_HERE:
		return;
	case MSG_BEAT:
	case MSG_PING:
	case MSG_PING_ACK:
	case MSG_PING_REQ:
	case MSG_PING_REQ_ACK:
	case MSG_VIEW:
	case MSG_LOOK:
	case MSG_JOIN:
	case MSG_STORED:
		m.handle(std::move(msg));
		return;
	default:
		break;
	}
	if (d.takes_now(msg)) {
		d.immediate(std::move(msg));
		return;
	}
	if (d.busy) {			// the data's messages wait for the step being computed
		d.later.push_back(std::move(msg));
		return;
	}
	d.handle(std::move(msg));
	d.between_steps();
}

void Core::closed(uint64_t t, int peer)
{
	now = t;
	if (peer >= 0 && peer < lay.N) {
		m.prober.closed(peer);
		d.peer_closed(peer);
	}
	drain();
}

void Core::tick(uint64_t t)
{
	now = t;
	m.tick();
	d.tick();
	drain();
}

void Core::part_out(uint64_t t, uint32_t ep, uint32_t seq, uint64_t round, int32_t pos, uint32_t sync,
		    std::vector<char> &&part)
{
	now = t;
	if (ep != epoch)
		return;
	d.part_out(seq, round, pos, sync, std::move(part));
	drain();
}

void Core::done(uint64_t t, uint32_t ep, Done &&dn)
{
	now = t;
	if (ep != epoch)
		return;
	d.done(std::move(dn));
	drain();
}

void Core::out_of_step(uint64_t t, uint32_t ep, uint32_t seq)
{
	now = t;
	if (ep != epoch)
		return;
	d.out_of_step(seq);
	drain();
}

void Core::snapshot_ready(uint64_t t, uint32_t ep, uint32_t seq, int32_t n_past, std::vector<char> &&blob)
{
	now = t;
	if (ep != epoch)
		return;
	d.snapshot_ready(seq, n_past, std::move(blob));
	drain();
}

void Core::loaded(uint64_t t, uint32_t ep, bool ok)
{
	now = t;
	if (ep != epoch)
		return;
	share = ok ? reading : -1;
	reading = -1;
	m.loaded(ok);
	drain();
}

// what the storage holds is the compute side's to say: a copy it finished is recorded even if the
// epoch it was asked in is over
void Core::stored(uint64_t t, int seat)
{
	now = t;
	m.now_stored(seat);
	drain();
}

// a share read: a new epoch; every state goes (Data drops what it knew of them first)
void Core::load(int q, int from)
{
	epoch++;
	share = -1;
	reading = q;
	d.new_epoch();
	io.load(q, from, epoch);
}

void Core::send(int to, Msg &&msg)
{
	msg.h.src = id;
	msg.h.inc = (uint16_t)inc;
	const int q = seat();
	if (msg.h.from < 0 && q >= 0) {
		msg.h.from = q;
		msg.h.gen = m.view.seat[q].gen;
	}
	msg.h.bytes = (uint32_t)msg.data.size();
	if (to == id) {			// to itself: after the event being handled
		selfq.push_back(std::move(msg));
		return;
	}
	if (to >= 0)
		io.send(to, std::move(msg));
}

void Core::send_seat(int q, Msg &&msg)
{
	msg.h.to = q;
	const int p = m.view.seat[q].primary();
	if (p >= 0)
		send(p, std::move(msg));
}

Msg Core::msg(MsgType t)
{
	Msg x = make_msg(t, 0, 0, id, 0);
	x.h.src = id;
	x.h.inc = (uint16_t)inc;
	return x;
}

void Core::logf(const char *fmt, ...)
{
	char buf[1024];
	int k = snprintf(buf, sizeof(buf), "node %d: ", id);
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf + k, sizeof(buf) - k, fmt, ap);
	va_end(ap);
	io.log(buf);
}
