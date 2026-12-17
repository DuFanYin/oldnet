#include "protocol/requester/requester.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

#include "protocol/order.h"
#include "protocol/request_steps.h"

using namespace base;

namespace protocol {

Requester::Requester(const Layout &l, const Settings &s, NodeNetwork &io, int id, uint32_t req_id, std::vector<int32_t> prompt, int n_gen)
	: lay(l), set(s), id(id), req_id(req_id), M(RequestSteps((int)prompt.size(), s.chunk_len).M()), io(io), tokens_(n_gen)
{
	req.requester = id;
	req.prompt = std::move(prompt);
	req.n_gen = n_gen;
	req.chunk_len = set.chunk_len;
}

// a message of this requester, of the request's first attempt (it knows of no other)
Msg Requester::msg(MsgKind k) const
{
	Msg m = make_msg((uint16_t)k, req_id, 0, 0, 0);
	m.h.attempt = make_attempt(1, -1);
	m.h.src = id;
	m.h.from = -1;
	return m;
}

// The request to every node, reliably: any of them may become its client, and stage 0 computes from it
void Requester::start(uint64_t t)
{
	if (!fits()) {
		io.log("requester " + std::to_string(id) + ": request " + std::to_string(req_id) + " does not fit in the nodes' " +
		       std::to_string(set.n_ctx) + " positions: not sent");
		return;
	}
	now_ = started_ = t;
	req.key = t;
	tokens_.start(t);
	on_ = true;
	for (int n = 0; n < lay.N; n++) {
		Msg m = msg(K_REQUEST);
		m.data = pack_request(req);
		io.send(n, std::move(m));
	}
}

void Requester::message(uint64_t t, Msg &&m)
{
	now_ = t;
	if (!on_ || m.h.req_id != req_id || (!lay.is_node(m.h.src) && !lay.is_client(m.h.src)))
		return;
	if (m.h.type == K_VALUE)
		token_msg(m, m.h.src);
	else if (m.h.type == K_PULL)
		request_pulled(m);
}

// A node pulls the request (it lacks it, and heard of it from this requester's pulls of the tokens): given it, reliably
void Requester::request_pulled(const Msg &m)
{
	std::vector<ValueName> names;
	if (!unpack_names(m.data, names) || std::none_of(names.begin(), names.end(), [](const ValueName &n) { return n.kind == V_REQ; }))
		return;
	Msg a = msg(K_REQUEST);
	a.data = pack_request(req);
	io.send(m.h.src, std::move(a));
}

// A token, from the client that hands it on or a node that answers a pull: collected, those it adds logged
void Requester::token_msg(const Msg &m, int src)
{
	const ValueName n = value_name(m.h);
	const int k = n.step - (M - 1);
	if (n.kind != V_TOKEN || k < 0 || k >= req.n_gen || m.data.size() < 4)
		return;
	if (lay.is_client(src)) {
		client_ = src;
		client_heard = now_;
	}
	int32_t tok;
	memcpy(&tok, m.data.data(), 4);
	const CollectedTokens::Came c = tokens_.came(k, tok, now_);
	char buf[160];
	if (!c.fresh) {
		if (c.had != tok) {
			snprintf(buf, sizeof(buf), "requester %d: WRONG: request %u token %d: %d from %d, had %d", id, req_id, k, tok, src,
				 c.had);
			io.log(buf);
		}
		return;
	}
	for (size_t i = c.from; i < tokens_.out().size(); i++) {
		snprintf(buf, sizeof(buf), "requester %d: request %u token %zu (from %s %d)", id, req_id, i,
			 lay.is_client(src) ? "client" : "node", lay.device_of(src));
		io.log(buf);
	}
	if (done()) {
		snprintf(buf, sizeof(buf), "requester %d: request %u has every token", id, req_id);
		io.log(buf);
	}
}

void Requester::tick(uint64_t t)
{
	now_ = t;
	if (!on_ || done())
		return;
	const uint64_t P = ms_ns(set.poll_ms);
	if (now_ - tokens_.pulled_at() >= P && (now_ - tokens_.last_came() >= P || tokens_.lacks_earlier()))
		pull();
}

// The tokens it lacks next, by name, of the client it last heard from (within gone_ms) and of a few nodes, which
// turn from one round of pulls to the next: every node holds the tokens (its client's polls carry them)
void Requester::pull()
{
	std::vector<ValueName> names;
	for (int t : tokens_.missing())
		names.push_back(ValueName{ V_TOKEN, 0, 0, M - 1 + t });
	if (names.empty())
		return;
	tokens_.pulled(now_);
	std::vector<int> whom;
	if (client_ >= 0 && now_ - client_heard <= ms_ns(set.gone_ms))
		whom.push_back(client_);
	constexpr int NODES_ASKED = 3;
	const int r = (int)(order_start(id, pulls++) % (uint64_t)lay.N);
	for (int i = 0; i < NODES_ASKED && i < lay.N; i++)
		whom.push_back((r + i * lay.N / NODES_ASKED) % lay.N);
	for (int x : whom) {
		Msg m = msg(K_PULL);
		m.data = pack_names(names);
		io.datagram(x, std::move(m));
	}
}

}	// namespace protocol
