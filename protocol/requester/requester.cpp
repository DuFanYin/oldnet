#include "protocol/requester/requester.h"

#include <algorithm>
#include <format>
#include <string>

#include "protocol/order.h"
#include "protocol/request_steps.h"


namespace protocol {

Requester::Requester(const Layout &l, const Settings &s, NodeNetwork &io, int id, uint32_t request_id, std::vector<int32_t> prompt, int n_gen)
	: layout(l), set(s), id(id), request_id(request_id), M(RequestSteps((int)prompt.size(), s.chunk_len).M()), io(io), tokens_(n_gen)
{
	request_.requester = id;
	request_.prompt = std::move(prompt);
	request_.n_gen = n_gen;
	request_.chunk_len = set.chunk_len;
}

// a message of this requester, of the request's first attempt (it knows of no other)
Msg Requester::msg(MsgKind k) const
{
	Msg m = make_msg(k, request_id, 0, 0, 0);
	m.h.attempt = make_attempt(1, -1);
	m.h.src = id;
	m.h.from = -1;
	return m;
}

// The request to every node, reliably: any of them may become its coordinator, and stage 0 computes from it
void Requester::start(uint64_t t)
{
	if (!fits()) {
		io.log(std::format("requester {}: request {} does not fit in the nodes' {} positions: not sent", id, request_id,
				   set.n_ctx));
		return;
	}
	now_ = started_ = t;
	request_.key = t;
	tokens_.start(t);
	on_ = true;
	for (int n = 0; n < layout.N; n++) {
		Msg m = msg(MsgKind::request);
		m.data = pack_request(request_);
		io.send(n, std::move(m));
	}
}

void Requester::message(uint64_t t, Msg &&m)
{
	now_ = t;
	if (!on_ || m.h.request_id != request_id || (!layout.is_node(m.h.src) && !layout.is_coordinator(m.h.src)))
		return;
	if (m.h.type == MsgKind::value)
		token_msg(m, m.h.src);
	else if (m.h.type == MsgKind::pull)
		request_pulled(m);
}

// A node pulls the request (it lacks it, and heard of it from this requester's pulls of the tokens): given it, reliably
void Requester::request_pulled(const Msg &m)
{
	PullMsg p;
	if (!decode(m, p) || std::none_of(p.items.begin(), p.items.end(), [](const PullItem &w) { return w.name.kind == v_request; }))
		return;
	Msg a = msg(MsgKind::request);
	a.data = pack_request(request_);
	io.send(m.h.src, std::move(a));
}

// A token, from the coordinator that hands it on or a node that answers a pull: collected, those it adds logged
void Requester::token_msg(const Msg &m, int src)
{
	const ValueName n = value_header(m.h).name;
	const int k = n.step - (M - 1);
	const int32_t tok = token_in(m.data);
	if (n.kind != v_token || k < 0 || k >= request_.n_gen || tok == no_token)
		return;
	if (layout.is_coordinator(src)) {
		coordinator_ = src;
		coordinator_heard = now_;
	}
	const CollectedTokens::Came c = tokens_.came(k, tok, now_);
	if (!c.fresh) {
		if (c.had != tok)
			io.log(std::format("requester {}: WRONG: request {} token {}: {} from {}, had {}", id, request_id, k, tok, src, c.had));
		return;
	}
	for (size_t i = c.from; i < tokens_.out().size(); i++)
		io.log(std::format("requester {}: request {} token {} (from {} {})", id, request_id, i,
				   layout.is_coordinator(src) ? "coordinator" : "node", layout.device_of(src)));
	if (done())
		io.log(std::format("requester {}: request {} has every token", id, request_id));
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

// The tokens it lacks next, by name, of the coordinator it last heard from (within failure_timeout_ms) and of a few nodes, which
// turn from one round of pulls to the next: every node holds the tokens (its coordinator's polls carry them)
void Requester::pull()
{
	PullMsg pull;
	for (int t : tokens_.missing())
		pull.items.push_back(question(ValueName{ v_token, 0, 0, M - 1 + t }));
	if (pull.items.empty())
		return;
	tokens_.pulled(now_);
	std::vector<int> whom;
	if (coordinator_ >= 0 && now_ - coordinator_heard <= ms_ns(set.failure_timeout_ms))
		whom.push_back(coordinator_);
	constexpr int nodes_asked = 3;
	const int r = (int)(order_start(id, pulls++) % (uint64_t)layout.N);
	for (int i = 0; i < nodes_asked && i < layout.N; i++)
		whom.push_back((r + i * layout.N / nodes_asked) % layout.N);
	for (int x : whom) {
		Msg m = msg(MsgKind::pull);
		encode(m, pull);
		io.datagram(x, std::move(m));
	}
}

}	// namespace protocol
