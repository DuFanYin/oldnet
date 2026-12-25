#include "protocol/requester/requester.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace protocol {

Requester::Requester(const Layout &l, const ModelShape &m, const Settings &s, NodeNetwork &n, int id, uint32_t number, std::vector<int32_t> prompt, int n_gen)
	: layout(l), terms(terms_of(s, m)), switches(switches_of(s)), times(timing_of(s)), group(group_identity(l, terms, times)), id(id), request_id{ id, number }, net(n), graph(l, terms),
	  ev(times, terms.link, l.N, terms.lanes), roster(id, l, times, terms.link, graph)
{
	req.id = request_id;
	req.n_gen = n_gen;
	req.chunk_len = s.chunk_len;
	req.prompt = std::move(prompt);
}

void Requester::start(uint64_t t)
{
	now = started_ = t;
	if (!fits((int)req.prompt.size(), req.chunk_len, req.n_gen, terms.n_ctx))
		return;
	on_ = true;
	req_bytes = encode_request(req);
	steps = RequestSteps((int)req.prompt.size(), req.chunk_len, req.n_gen);
	told_.admission.request = request_id;
	told_.collected = steps.M() - 1;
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
	Datagram d;
	if (!on_ || !decode(bytes, group, d))
		return;
	d.from = from;
	ev.own_echo(d);
	if (!layout.is_node(from))
		return;
	for (const Section &s : d.sections)
		hear(s);
	over_ = over_ || (d.self.role && d.over && told_.done);
	ev.heard(d, now);
	const bool back = roster.heard(d, ev.life, now);	// who is where: its roster and the node's made the same
	if (d.piece && d.piece->name.request == request_id && d.piece->name.kind == Kind::token && d.piece->off == 0 && d.piece->total == 4 && d.piece->bytes.size() == 4) {
		int32_t token = no_token;
		memcpy(&token, d.piece->bytes.data(), 4);
		collect(d.piece->name.step, token);
	}
	// what a node asks of it: the request, and the tokens it collected
	bool gave = false;
	for (const Ask &a : d.asks) {
		std::vector<char> token(4);
		const std::vector<char> *v = nullptr;
		if (a.name.request != request_id)
			continue;
		if (a.name.kind == Kind::request)
			v = &req_bytes;
		else if (a.name.kind == Kind::token && a.name.step >= steps.M() - 1 && a.name.step < told_.collected) {
			memcpy(token.data(), &tokens_.out_[(size_t)(a.name.step - (steps.M() - 1))], 4);
			v = &token;
		}
		if (v)
			for (Piece &p : pieces_asked(a, *v, times.window(ev.link(from)))) {
				Datagram r = head_to(from);
				r.piece = std::move(p);
				send(from, std::move(r));
				gave = true;
			}
	}
	if (!gave && d.asking)
		send(from, head_to(from));
	talk();
	if (back && roster.due(from))	// (none went to it since)
		send(from, head_to(from));
}

// what a node says of a lane: its request admitted into it (of two admissions the later), what is told of it; or another's
// admitted into the lane it was in, later: its own waits again, unless it is done
void Requester::hear(const Section &s)
{
	const Admission &a = s.told.admission;
	if (a.epoch != 0 && a.request == request_id && a > told_.admission) {
		const Told mine = std::exchange(told_, s.told);
		told_.done = mine.done;
		told_.collected = mine.collected;
		lane = s.lane;
	} else if (s.lane == lane && a > told_.admission) {
		if (!told_.done) {
			Told mine;
			mine.admission.request = request_id;
			mine.collected = told_.collected;
			told_ = mine;
			lane = no_lane;
			asked.clear();
		}
	} else if (s.lane == lane && a == told_.admission)
		told_.join(s.told);	// the attempt and the low watermark: whose records say they hold a token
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

// one that says it holds the role, the first in the order; else one that a node it hears follows
int32_t Requester::coordinator() const
{
	int32_t c = -1, followed = -1;
	auto first = [&](int32_t &best, int32_t x) {
		if (best < 0 || order_of(x, layout.N) < order_of(best, layout.N))
			best = x;
	};
	for (const auto &[x, e] : ev.seen) {
		if (!layout.is_node(x) || !ev.fresh(x, now))
			continue;
		if (e.self.role)
			first(c, x);
		else if (const int32_t y = e.self.coordinator; layout.is_node(y) && !ev.fresh(y, now) && ev.follows_one_there(e, now))
			first(followed, y);
	}
	return c >= 0 ? c : followed;
}

// the first nodes in the order not absent, as many as hear one another before one takes the role; with fewer, those taken
// as absent in turn (asked is how one is heard again): the first of them not heard to say it cannot be spared (it would
// leave its shard without a node) before the others. The turn is the poll period's, by the clock: whom it tells follows
// from what it heard and from the time, never from how often it told, so that an answer that changes nothing it heard
// brings no telling anew
std::vector<int32_t> Requester::first_nodes() const
{
	std::vector<int32_t> out;
	const int most = std::max(terms.order_asked, 1);
	const uint32_t period = (uint32_t)((now - started_) / times.poll);
	for (int32_t k = 0; k < layout.N && (int)out.size() < most; k++)
		if (const int32_t x = at_order(k, layout.N); !ev.absent(x, now))
			out.push_back(x);
	for (int32_t k = 0; k < layout.N && (int)out.size() < most; k++)
		if (const int32_t x = (int32_t)((period * (uint32_t)most + (uint32_t)k) % (uint32_t)layout.N); ev.absent(x, now))
			out.push_back(x);
	std::stable_partition(out.begin(), out.end(), [&](int32_t x) {
		const Entry *e = ev.fresh_entry(x, now);
		return !e || e->self.spare;
	});
	return out;
}

bool Requester::holds(int32_t x, const Entry &e, const Name &n) const
{
	const Heard *h = ev.fresh_said(x, e, lane, now);
	return h && h->told.admission == told_.admission && graph.holds(e.self, h->rec, told_, terms.request.retention_steps, n);
}

// The node token i is asked of (last: the one asked last): one whose record says it holds it; else, if any will do, of
// the token's candidates (Graph::candidates) one that is to make it, where asks are kept (the ask waits there); else
// each in the token's turn (Evidence::next_in_turn)
int32_t Requester::token_target(int32_t i, int32_t last, bool any) const
{
	const Name n = token_name(request_id, i);
	std::vector<int32_t> xs;
	for (const auto &[x, e] : ev.seen)
		if (layout.is_node(x) && holds(x, e, n))
			xs.push_back(x);
	if (xs.empty() && !any)
		return -1;
	if (any)
		for (int32_t x : graph.candidates(n))
			if (x != id && std::find(xs.begin(), xs.end(), x) == xs.end())
				xs.push_back(x);
	auto one = [&](auto is) {
		return ev.classified(xs, lane, now, [&](int32_t x, const Entry &e) { return std::pair<int, int32_t>{ is(x, e), 0 }; }, last, (uint32_t)id).node;
	};
	int32_t x = one([&](int32_t y, const Entry &e) { return holds(y, e, n); });
	if (x < 0 && switches.asks_kept)
		x = one([&](int32_t y, const Entry &e) {
			const Heard *h = ev.fresh_said(y, e, lane, now);
			return !holds(y, e, n) && h && h->told.admission == told_.admission && graph.makes(y, e.self, h->rec, told_, terms.request.retention_steps, n);
		});
	return x >= 0 ? x : ev.next_in_turn(xs, now, (uint32_t)id, last, -1);
}

void Requester::talk()
{
	if (!on_)
		return;
	// the coordinator: told each poll period what it has, until it says that every node knows it is done. That the
	// coordinator knows is not enough: gone before it told another, it would leave none who does, and the request's KV
	// caches and checkpoints kept
	const int32_t c = coordinator();
	const std::vector<int32_t> to = c >= 0 ? std::vector<int32_t>{ c } : first_nodes();
	if (!over_ && !to.empty() && (told_at == 0 || to.front() != told_to || now - told_at >= times.poll)) {
		told_at = now;
		told_to = to.front();
		for (int32_t x : to) {
			Datagram d = head_to(x);
			d.asking = true;
			send(x, std::move(d));
		}
	}
	if (told_.done || lane == no_lane)
		return;
	// the next token, of a node that holds it or else one that may; a few after it, of nodes that hold them
	std::map<int32_t, Datagram> out;
	for (int32_t i = told_.collected; i < std::min(told_.collected + 4, steps.L()); i++) {
		if (ahead.count(i))
			continue;
		auto &[at, of] = asked.try_emplace(i, 0, -1).first->second;
		if (at != 0 && now - at < times.ask_again(terms.link))
			continue;
		const int32_t x = token_target(i, of, i == told_.collected);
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
	d.self.coordinator = told_to;
	d.sections.push_back(Section{ lane, told_, {} });
	d.roster = roster.digest();
	const size_t size = header_size(d);
	d.entries = roster.tell(to, header_most > size ? header_most - size : 0, now, ev.answering_entry(to, now) != nullptr);
	return d;
}

void Requester::send(int32_t to, Datagram &&d)
{
	if (d.asking)
		ev.asking(to, now);
	if (!d.entries.empty())
		roster.told(to, d.stamp.t, now);
	net.send(to, encode(d, group));
}

}	// namespace protocol
