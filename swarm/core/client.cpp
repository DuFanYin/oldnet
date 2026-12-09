#include "swarm/core/client.h"

#include <cstring>

ClientCore::ClientCore(Io &io_, int nodes_, int first, std::vector<std::vector<int32_t>> prompts, int n_gen_, int conc,
		       uint64_t stall, std::string ip_, int port_, uint64_t seed)
	: io(io_), nodes(nodes_), n_gen(n_gen_), concurrency(conc), stall_ns(stall), ip(std::move(ip_)), port(port_),
	  owner(first), rng(seed)
{
	for (auto &p : prompts)
		reqs.push_back(Req{ std::move(p), 0, {}, {}, false });
}

void ClientCore::start(uint64_t t)
{
	now = heard = t;
	while (next < reqs.size() && next < (size_t)concurrency)
		send_next();
}

void ClientCore::address(std::vector<char> &d) const
{
	const int32_t p = port;
	d.insert(d.end(), (const char *)&p, (const char *)&p + sizeof(p));
	d.insert(d.end(), ip.begin(), ip.end());
}

void ClientCore::send_next()
{
	Req &r = reqs[next];
	Msg m = make_msg(MSG_REQUEST, next + 1, n_gen, 0, r.prompt.size());
	m.data.assign((const char *)r.prompt.data(), (const char *)(r.prompt.data() + r.prompt.size()));
	address(m.data);
	m.h.bytes = (uint32_t)m.data.size();
	r.sent = now;
	io.send(owner, std::move(m));
	next++;
}

// what it has, to the owner it now talks to
void ClientCore::resume()
{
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
		m.h.bytes = (uint32_t)m.data.size();
		io.send(owner, std::move(m));
	}
}

void ClientCore::go_to(int n)
{
	if (n != owner)
		io.log("client: the owner is node " + std::to_string(n) + " now");
	owner = n;
}

void ClientCore::message(uint64_t t, Msg &&m)
{
	now = t;
	if (stopped)
		return;
	switch (m.h.type) {
	case MSG_KEEPALIVE:
		if (m.h.src == owner)
			heard = now;
		return;
	case MSG_HERE:			// a new owner
		go_to(m.h.pos);
		resume();
		heard = now;
		return;
	case MSG_PING_ACK: {		// an answer while looking for the owner: seat 0's entry
		const size_t head = sizeof(int32_t) + sizeof(uint64_t);
		int q;
		Entry e;
		if (m.h.seq != asking || m.data.size() <= head ||
		    !unpack_entry(m.data.data() + head, m.data.size() - head, q, e) || q != 0 || e.primary() < 0)
			return;
		if (!found || e.newer_than(best)) {
			best = e;
			found = true;
		}
		return;
	}
	case MSG_OUTPUT: {
		if (m.h.seq < 1 || m.h.seq > reqs.size())
			return;
		heard = now;
		Req &r = reqs[m.h.seq - 1];
		if (r.done || m.h.step != r.toks.size() + 1)
			return;		// had it already (or out of order: it comes again after RESUME)
		int32_t tok;
		memcpy(&tok, m.data.data(), sizeof(tok));
		r.toks.push_back(tok);
		r.at.push_back(now);
		if (r.toks.size() >= (size_t)n_gen) {
			r.done = true;
			finished++;
			if (next < reqs.size())
				send_next();
			else if (all_done()) {
				Msg sd = make_msg(MSG_SHUTDOWN, 0, 0, 0, 0);
				sd.h.flags = 1;
				io.send(owner, std::move(sd));
				stopped = true;
			}
		}
		return;
	}
	default:
		return;
	}
}

void ClientCore::tick(uint64_t t)
{
	now = t;
	if (stopped || all_done())
		return;
	if (ask_until && now >= ask_until) {	// done looking: the greatest entry's primary
		ask_until = 0;
		if (found)
			go_to(best.primary());
		resume();			// what it has, to the owner (the same one too)
		heard = now;
		return;
	}
	if (ask_until || now - heard <= stall_ns)
		return;
	// nothing for too long: who is seat 0's primary now? (16 nodes at random, 1 s for answers)
	asking++;
	found = false;
	ask_until = now + 1000000000ULL;
	for (int i = 0; i < 16 && i < nodes; i++) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		const int n = (int)((rng >> 33) % (uint64_t)nodes);
		Msg p = make_msg(MSG_PING, asking, 0, 0, 0);
		p.h.to = 0;
		address(p.data);
		p.h.bytes = (uint32_t)p.data.size();
		io.send(n, std::move(p));
	}
}
