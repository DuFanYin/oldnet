#include "protocol/requester/requester.h"

#include <algorithm>
#include <format>
#include <string>

#include "protocol/order.h"
#include "protocol/request_steps.h"


namespace protocol {

Requester::Requester(const Layout &l, const Settings &s, NodeNetwork &io, Uplink &up, int id, uint32_t request_id,
		     std::vector<int32_t> prompt, int n_gen)
	: layout(l), set(s), id(id), request_id(request_id), M(RequestSteps((int)prompt.size(), s.chunk_len).M()), io(io), up(up),
	  tokens_(n_gen)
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

// The request to every node, in pieces as a value goes (a node puts them together as a value's): any of them may become
// its coordinator, and stage 0 computes from it
void Requester::start(uint64_t t)
{
	const Event e(*this, t);
	if (!fits(request_, set.n_ctx)) {
		io.log(std::format("requester {}: request {} does not fit in the nodes' {} positions: not sent", id, request_id,
				   set.n_ctx));
		return;
	}
	started_ = t;
	request_.key = t;
	tokens_.start(t);
	on_ = true;
	request_bytes = bytes_of(pack_request(request_));
	for (int n = 0; n < layout.N; n++)
		send_request(n);
}

void Requester::send_request(int n)
{
	up.put_run(io, n, PieceRun::of(msg(MsgKind::request).h, request_bytes, up.piece_max()));
}

void Requester::pace()
{
	if (const uint64_t w = up.pace(now))
		io.wake_at(w);
}

void Requester::woken(uint64_t t)
{
	const Event e(*this, t);
}

void Requester::message(uint64_t t, Msg &&m)
{
	const Event e(*this, t);
	if (!on_ || m.h.request_id != request_id || (!layout.is_node(m.h.src) && !layout.is_coordinator(m.h.src)))
		return;
	if (m.h.type == MsgKind::value)
		token_msg(m, m.h.src);
	else if (m.h.type == MsgKind::pull)
		request_pulled(m);
}

// A node pulls the request (it lacks it, and heard of it from this requester's pulls of the tokens): given it, in pieces
void Requester::request_pulled(const Msg &m)
{
	PullMsg p;
	if (!decode(m, p) || std::none_of(p.items.begin(), p.items.end(), [](const PullItem &w) { return w.name.kind == v_request; }))
		return;
	send_request(m.h.src);
}

// A token, from the coordinator that hands it on or a node that answers a pull: collected, those it adds logged
void Requester::token_msg(const Msg &m, int src)
{
	const std::optional<CarriedToken> t = token_carried(value_header(m.h).name, m.data, M, request_.n_gen);
	if (!t)
		return;
	if (layout.is_coordinator(src)) {
		coordinator = src;
		coordinator_heard = now;
	}
	const CollectedTokens::Came c = tokens_.came(t->k, t->token, now);
	if (!c.fresh) {
		if (c.had != t->token)
			io.log(std::format("requester {}: WRONG: request {} token {}: {} from {}, had {}", id, request_id, t->k, t->token, src, c.had));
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
	const Event e(*this, t);
	if (!on_ || done())
		return;
	const uint64_t P = ms_ns(set.poll_ms);
	if (now - tokens_.pulled_at() >= P && (now - tokens_.last_came() >= P || tokens_.lacks_earlier()))
		pull();
}

// The tokens it lacks next, by name, of the coordinator it last heard from (within failure_timeout_ms) and of a few nodes, which
// turn from one round of pulls to the next: every node holds the tokens (its coordinator's polls carry them)
void Requester::pull()
{
	PullMsg pull;
	for (int t : tokens_.missing())	// the first it lacks, as many as one datagram holds: the rest at its next pulls
		if (pull.items.size() < pull_questions_most(up.datagram_max()))
			pull.items.push_back(question(ValueName{ v_token, 0, 0, M - 1 + t }));
	if (pull.items.empty())
		return;
	tokens_.pulled(now);
	std::vector<int> whom;
	if (coordinator >= 0 && now - coordinator_heard <= ms_ns(set.failure_timeout_ms))
		whom.push_back(coordinator);
	constexpr int nodes_asked = 3;
	const int r = (int)(order_start(id, pulls++) % (uint64_t)layout.N);
	for (int i = 0; i < nodes_asked && i < layout.N; i++)
		whom.push_back((r + i * layout.N / nodes_asked) % layout.N);
	for (int x : whom) {
		Msg m = msg(MsgKind::pull);
		encode(m, pull);
		up.put(io, x, std::move(m));
	}
}

}	// namespace protocol
