#include "protocol/requester/requester.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace protocol {

Requester::Requester(const Layout &l, const ModelShape &m, const Settings &s, NodeNetwork &n, int id, std::vector<int32_t> prompt, int n_gen)
	: layout(l), terms(terms_of(s, m)), switches(switches_of(s)), times(timing_of(s)), group(group_identity(l, terms, times)), id(id), request_id(req.id), net(n), graph(l, terms),
	  ev(times, terms.link, l.N), enough_((size_t)std::min(s.nodes_said, l.S))
{
	req.id = RequestId{ id, 0 };
	req.n_gen = n_gen;
	req.chunk_len = s.chunk_len;
	req.prompt = std::move(prompt);
}

void Requester::start(uint64_t t, uint32_t used)
{
	now = started_ = t;
	used_ = used;
	if (!fits((int)req.prompt.size(), req.chunk_len, req.n_gen, terms.n_ctx))
		return;
	on_ = true;
	steps = RequestSteps((int)req.prompt.size(), req.chunk_len, req.n_gen);
	collected_ = steps.M() - 1;
	talk();
}

void Requester::tick(uint64_t t)
{
	now = std::max(now, t);
	if (on_)
		ev.repeat_unanswered_asks(now, [&](int32_t x) {	// who was asked and did not answer: again
			Datagram d = head_to(x);
			d.asking = true;
			send(x, std::move(d));
		});
	talk();
}

void Requester::message(uint64_t t, int from, std::vector<char> &&bytes)
{
	now = std::max(now, t);
	if (!on_)
		return;
	// a token, a piece alone in its datagram, of a node: it says nothing else, and its sender is not heard by it
	if (Piece p; decode_piece(bytes, group, p)) {
		if (layout.is_node(from) && p.name.request == request_id && p.name.kind == Kind::token && p.off == 0 && p.total == 4 && p.bytes.size() == 4) {
			int32_t token = no_token;
			memcpy(&token, p.bytes.data(), 4);
			collect(p.name.step, token);
			talk();
		}
		return;
	}
	Datagram d;
	if (!decode(bytes, group, d))
		return;
	d.from = from;
	ev.own_echo(d);
	if (!layout.is_node(from))
		return;
	hear(d);
	ev.heard(d, now);
	// what a node asks of it: the request, and the tokens it collected, each piece alone in its datagram; and the ask
	// is answered with what it says
	for (const Ask &a : d.asks) {
		std::vector<char> token(4);
		const std::vector<char> *v = nullptr;
		if (a.name.request != request_id)
			continue;
		if (a.name.kind == Kind::request)
			v = &req_bytes;
		else if (a.name.kind == Kind::token && a.name.step >= steps.M() - 1 && a.name.step < collected_) {
			memcpy(token.data(), &tokens_.out_[(size_t)(a.name.step - (steps.M() - 1))], 4);
			v = &token;
		}
		if (v)
			for (const Piece &p : pieces_asked(a, *v, times.window(ev.link(from))))
				net.send(from, encode_piece(p, id, group));
	}
	if (d.asking)
		send(from, head_to(from));
	talk();
}

// It says this number from here on: its request's, or, once that is done, the one after
void Requester::says(uint32_t number)
{
	used_ = number;
	wrote_.clear();
	spoke_.clear();
}

// What a node says: how far the requests' numbers are, by which its request is named; and what it has written of the
// requester's: this request, with so many tokens, or a number past it
void Requester::hear(const Datagram &d)
{
	if (!req.id.number && d.next) {
		says(std::max(d.next, used_ + 1));
		req.id.number = used_;
		req_bytes = encode_request(req);
	}
	for (const RequestSaid &s : d.requests) {
		if (s.request.requester != id || !req.id.number)
			continue;
		has_[d.from] = s.request == req.id ? std::max(s.tokens, 0) : 0;
		if (s.request.number == used_ && (done() || s.tokens >= 0))
			wrote_.insert(d.from);
		else
			wrote_.erase(d.from);
		refused_ = refused_ || s.request.number > used_;
	}
}

void Requester::collect(int32_t step, int32_t token)
{
	if (step < collected_ || step >= steps.L() || token == no_token)
		return;
	ahead[step] = token;
	for (auto it = ahead.find(collected_); it != ahead.end(); it = ahead.find(collected_)) {
		tokens_.out_.push_back(it->second);
		tokens_.came_at_.push_back(now);
		ahead.erase(it);
		collected_++;
	}
	std::erase_if(asked, [&](const auto &kv) { return kv.first < collected_; });
	if (done())
		says(req.id.number + 1);
}

// node x holds token n: by its record of the request it computes, or by what it said of this one
bool Requester::holds(int32_t x, const Entry &e, const Name &n) const
{
	const auto has = has_.find(x);
	return ev.fresh(e, now) && ((e.said.request == request_id && graph.holds(e.self, e.said.rec, n)) || (has != has_.end() && n.step - (steps.M() - 1) < has->second));
}

// The node token i is asked of (last: the one asked last): one whose record says it holds it, each time the next of
// them, so that none that says so and gives nothing is stayed with (a token is one piece); else, if any will do, of
// the token's candidates (Graph::candidates) one that is to make it, where asks are kept (the ask waits there); else
// each in the token's turn (Evidence::next_in_turn)
int32_t Requester::token_target(int32_t i, int32_t last, bool any) const
{
	const Name n = token_name(request_id, i);
	std::vector<int32_t> xs;
	for (const auto &[x, e] : ev.seen)
		if (layout.is_node(x) && holds(x, e, n))
			xs.push_back(x);
	if (const int32_t x = ev.next_in_turn(xs, now, (uint32_t)id, last, -1); x >= 0 || !any)
		return x;
	for (int32_t x : graph.candidates(n).list())
		if (x != id && std::find(xs.begin(), xs.end(), x) == xs.end())
			xs.push_back(x);
	const auto makes = [&](int32_t x, const Entry &e) {
		return (int)(!holds(x, e, n) && e.said.request == request_id && graph.makes(x, e.self, e.said.rec, n));
	};
	const int32_t x = switches.asks_kept ? ev.classified(xs, now, makes, last, (uint32_t)id).node : -1;
	return x >= 0 ? x : ev.next_in_turn(xs, now, (uint32_t)id, last, -1);
}

void Requester::talk()
{
	if (!on_)
		return;
	// Whom it speaks to, each once a poll period: of the nodes in its order (another requester's begins elsewhere) that
	// answer, or that it is time to ask again, the first so many as are still to write what it says; the first alone, once
	// there are enough, or before its request has a name
	if (!over()) {
		const bool gathers = req.id.number && wrote_.size() < enough_;
		size_t left = gathers ? enough_ - wrote_.size() : 1;
		for (int32_t k = 0; k < layout.N && left > 0; k++) {
			const int32_t x = (int32_t)(((uint32_t)id + (uint32_t)k) % (uint32_t)layout.N);
			if ((gathers && wrote_.count(x)) || (ev.quiet(x, now) && !ev.ask_due(x, now)))
				continue;
			left--;
			const auto [at, first] = spoke_.try_emplace(x, now);
			if (!first && now - at->second < times.poll && !ev.quiet(x, now))
				continue;
			at->second = now;
			Datagram d = head_to(x);
			d.asking = true;
			send(x, std::move(d));
		}
	}
	if (done() || wrote_.empty())
		return;
	// the next token, of a node that holds it or else one that may; a few after it, of nodes that hold them
	std::map<int32_t, Datagram> out;
	for (int32_t i = collected_; i < std::min(collected_ + 4, steps.L()); i++) {
		if (ahead.count(i))
			continue;
		auto &[at, of] = asked.try_emplace(i, 0, -1).first->second;
		if (at != 0 && now - at < times.ask_again(terms.link))
			continue;
		const int32_t x = token_target(i, of, i == collected_);
		at = now;
		if (x < 0)
			continue;
		of = x;
		auto [it, first] = out.try_emplace(x);
		if (first) {
			it->second = head_to(x);
			it->second.asking = true;
		}
		it->second.asks.push_back(Ask{ token_name(request_id, i), 0, 0 });
	}
	for (auto &[x, d] : out)
		send(x, std::move(d));
}

Datagram Requester::head_to(int32_t to)
{
	Datagram d;
	d.from = id;
	d.stamp = Stamp{ ev.life, now };
	d.echo = ev.echo_for(to);
	if (req.id.number) {
		d.section.request = req.id;
		d.section.rec.prompt = true;
		d.section.rec.tokens = collected_;
		d.requests.push_back(done() ? RequestSaid{ { id, used_ }, -1 } : RequestSaid{ req.id, (int32_t)tokens_.out_.size() });
	}
	return d;
}

void Requester::send(int32_t to, Datagram &&d)
{
	if (d.asking)
		ev.asking(to, now);
	net.send(to, encode(d, group));
}

}	// namespace protocol
