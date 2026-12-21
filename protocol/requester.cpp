#include "protocol/requester.h"

#include <algorithm>
#include <cstring>

namespace protocol {

Requester::Requester(const Layout &l, const Settings &s, NodeNetwork &n, int id, uint32_t request_id, std::vector<int32_t> prompt, int n_gen)
	: layout(l), set(s), id(id), request_id(request_id), net(n), graph(l), ev(ms_ns(s.failure_timeout_ms))
{
	req.id = request_id;
	req.requester = id;
	req.n_gen = n_gen;
	req.chunk_len = s.chunk_len;
	req.prompt = std::move(prompt);
}

void Requester::start(uint64_t t)
{
	now = started_ = t;
	if (req.prompt.empty() || req.n_gen < 1 || !fits((int)req.prompt.size(), req.n_gen, set.n_ctx))
		return;
	on_ = true;
	req_bytes = encode_request(req);
	steps = RequestSteps((int)req.prompt.size(), req.chunk_len, req.n_gen);
	told_.request = request_id;
	told_.requester = id;
	told_.collected = steps.M() - 1;
	talk();
}

void Requester::tick(uint64_t t)
{
	now = std::max(now, t);
	talk();
}

void Requester::message(uint64_t t, int from, std::vector<char> &&bytes)
{
	now = std::max(now, t);
	Datagram d;
	if (!on_ || !decode(bytes, d))
		return;
	d.from = from;
	ev.own_echo(d);
	if (d.told.request == request_id)
		told_.join(d.told);	// the attempt and the low watermark: whose records say they hold a token
	if (ev.heard(d, now) && layout.is_node(from)) {
		for (auto it = guests.begin(); it != guests.end();) {
			it->second.erase(from);
			it = it->second.empty() ? guests.erase(it) : std::next(it);
		}
		if (!d.rec.role && d.rec.shard >= 0 && d.rec.shard < layout.S && d.rec.shard != layout.home(from))
			guests[d.rec.shard].insert(from);
	}
	if (d.piece && d.piece->name.kind == Kind::token && d.piece->off == 0 && d.piece->total == 4 && d.piece->bytes.size() == 4) {
		int32_t token = no_token;
		memcpy(&token, d.piece->bytes.data(), 4);
		collect(d.piece->name.step, token);
	}
	// what a node asks of it: the request, and the tokens it collected
	bool gave = false;
	for (const Ask &a : d.asks) {
		std::vector<char> token(4);
		const std::vector<char> *v = nullptr;
		if (a.name.kind == Kind::request)
			v = &req_bytes;
		else if (a.name.kind == Kind::token && a.name.step >= steps.M() - 1 && a.name.step < told_.collected) {
			memcpy(token.data(), &tokens_.out_[(size_t)(a.name.step - (steps.M() - 1))], 4);
			v = &token;
		}
		if (v)
			for (Piece &p : pieces_asked(a, *v, (uint32_t)set.window_kb * 1024)) {
				Datagram r = head_to(from);
				r.piece = std::move(p);
				send(from, std::move(r));
				gave = true;
			}
	}
	if (!gave && d.asking)
		send(from, head_to(from));
	talk();
}

void Requester::collect(int32_t step, int32_t token)
{
	if (step < told_.collected || step >= steps.L() || token == no_token)
		return;
	ahead[step] = token;
	for (auto it = ahead.find(told_.collected); it != ahead.end(); it = ahead.find(told_.collected)) {
		tokens_.out_.push_back(it->second);
		tokens_.came_at_.push_back(now);
		ahead.erase(it);
		told_.collected++;
	}
	std::erase_if(asked, [&](const auto &kv) { return kv.first < told_.collected; });
	if (done() && !told_.done) {
		told_.done = true;
		told_at = 0;	// told at once
	}
}

// the coordinator heard, the first in the order; else the first node in the order not absent, nor heard to say it cannot
// be spared (it would leave its shard without a node); else the first not absent
int32_t Requester::coordinator() const
{
	int32_t c = -1;
	for (const auto &[x, e] : ev.seen)
		if (layout.is_node(x) && ev.fresh(x, now) && e.rec.role && e.rec.request == request_id &&
		    (c < 0 || order_in(request_id, x, layout.N) < order_in(request_id, c, layout.N)))
			c = x;
	int32_t any = -1;
	for (int32_t k = 0; c < 0 && k < layout.N; k++) {
		const int32_t x = at_order(request_id, k, layout.N);
		if (ev.absent(x, now))
			continue;
		if (any < 0)
			any = x;
		if (const Entry *e = ev.fresh_entry(x, now); !e || e->rec.request != request_id || e->rec.spare)
			c = x;
	}
	return c >= 0 ? c : any;
}

// a node whose record says it holds token i; else, if any will do, whom to ask of the last stage's nodes
// (Evidence::whom_to_ask), in turn
int32_t Requester::token_target(int32_t i, uint32_t tries, bool any) const
{
	const Name n = token_name(i);
	auto holds = [&](int32_t x, const Entry &e) { return graph.holds(x, e.rec, told_, set.retention_steps, n); };
	std::vector<int32_t> xs;
	for (const auto &[x, e] : ev.seen)
		if (layout.is_node(x) && ev.fresh(x, now) && holds(x, e))
			xs.push_back(x);
	if (xs.empty() && !any)
		return -1;
	if (any)
		for (int32_t x : graph.nodes_of_stage(graph.LAST(), guests))
			xs.push_back(x);
	return ev.whom_to_ask(
		xs, now, holds, [&](int32_t x, const Entry &e) { return graph.makes(x, e.rec, told_, n); }, tries + (uint32_t)id);
}

void Requester::talk()
{
	if (!on_)
		return;
	// the coordinator: told each poll period what it collected; once it has every token, until it says it knows
	const int32_t c = coordinator();
	const Entry *e = c >= 0 ? ev.fresh_entry(c, now) : nullptr;
	const bool knows = told_.done && e && e->told.request == request_id && e->told.done;
	if (c >= 0 && !knows && (told_at == 0 || c != told_to || now - told_at >= ms_ns(set.poll_ms))) {
		Datagram d = head_to(c);
		d.asking = true;
		send(c, std::move(d));
		told_at = now;
		told_to = c;
	}
	if (told_.done)
		return;
	// the next token, of a node that holds it or else one that may; a few after it, of nodes that hold them
	std::map<int32_t, Datagram> out;
	for (int32_t i = told_.collected; i < std::min(told_.collected + 4, steps.L()); i++) {
		if (ahead.count(i))
			continue;
		auto &[at, tries] = asked[i];
		if (at != 0 && now - at < ms_ns(set.ask_again_ms))
			continue;
		const int32_t x = token_target(i, tries, i == told_.collected);
		if (x < 0)
			continue;
		at = now;
		tries++;
		auto [it, first] = out.try_emplace(x);
		if (first) {
			it->second = head_to(x);
			it->second.asking = true;
		}
		it->second.asks.push_back(Ask{ token_name(i), 0, 0 });
	}
	for (auto &[x, d] : out)
		send(x, std::move(d));
}

Datagram Requester::head_to(int32_t to) const
{
	Datagram d;
	d.from = id;
	d.stamp = Stamp{ ev.life, now };
	d.echo = ev.echo_for(to);
	d.told = told_;
	return d;
}

void Requester::send(int32_t to, Datagram &&d)
{
	if (d.asking)
		ev.asking(to, now);
	net.send(to, encode(d));
}

}	// namespace protocol
