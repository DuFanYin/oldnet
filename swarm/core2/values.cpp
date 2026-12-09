// Values: kept (R3), asked for by name (R4), given to whoever asks.
//
// A node that lacks a value it needs waits a while (the value is usually pushed to it), then asks
// for it by name, again and again at a fixed rate. It asks the nodes near it that can have it: those
// that make it on the seat it comes from, the nodes of its own seat (which take the same inputs),
// and for a token the conversation's clients. A node asked gives the value if it has it, whoever
// asks; if not, it answers with its record. When none of the nodes near by that make the value gives
// hope (it is not there, or its record says it is beyond that step or has no usable state), the
// asker asks everyone who can have it: the whole group that makes it and the whole group that takes
// it. From their records it can tell when the value is at a dead end: nobody has it and nobody will
// compute it again.
#include <algorithm>

#include "swarm/core2/core.h"

int Core::keep_of(const Conv &c, int32_t step, int T) const
{
	const bool segment = c.M >= 0 ? step < c.M : T > 1;
	return segment ? set.K_seg : set.K;
}

Msg Core::value_msg(const Conv &c, const Name &n, const Value &v) const
{
	Msg m = msg(K_VALUE, c.id, c.round);
	set_name(m.h, n, v.final);
	m.h.pos = v.pos;
	m.h.T = v.T;
	m.data = v.data;
	return m;
}

Msg Core::token_msg(const Conv &c, int32_t step, const Token &t) const
{
	Msg m = msg(K_VALUE, c.id, c.round);
	set_name(m.h, Name{ V_TOKEN, 0, 0, step });
	m.h.gen = (uint32_t)t.made;
	if (t.token != NO_TOKEN) {
		m.data.resize(4);
		memcpy(m.data.data(), &t.token, 4);
	}
	return m;
}

// the request as this node has it, with the generated tokens it has from the first on
Msg Core::request_msg(const Conv &c) const
{
	Request r = c.req;
	r.have.clear();
	for (int32_t s = c.M - 1;; s++) {
		auto it = c.ys.find(s);
		if (it == c.ys.end() || it->second.token == NO_TOKEN)
			break;
		r.have.push_back(it->second.token);
	}
	Msg m = msg(K_REQUEST, c.id, c.round);
	m.data = pack_request(r);
	return m;
}

// The prompt's steps and the last step are part of the request: the same for every node and for the
// whole conversation. A node learns them once, from the request or from a node that knows them (in
// a value handed on, in a snapshot). A sender that does not know them takes nothing away, and two
// who know must agree.
void Core::shape_in(Conv &c, int32_t M, int32_t last)
{
	if (M < 1)
		return;
	if (c.M < 1) {
		c.M = M;
		c.last = last;
	} else if (c.M != M || c.last != last)
		logf("WRONG: conversation %u: %d steps of prompt and last step %d, had %d and %d", c.id, M, last, c.M, c.last);
}

void Core::request_in(Conv &c, const Msg &m)
{
	Request r;
	if (!unpack_request(m.data, r) || r.n_gen < 1 || r.prompt.empty())
		return;
	if (!c.has_req) {
		c.div = Division((int)r.prompt.size(), r.seg_len);
		shape_in(c, c.div.M(), c.div.M() + r.n_gen - 2);
		c.req = std::move(r);
		c.has_req = true;
	} else
		c.req.have = std::move(r.have);
	for (size_t t = 0; t < c.req.have.size(); t++)
		set_token(c, c.M - 1 + (int32_t)t, c.req.have[t], 0, false);
	c.req.have.clear();
	advance(c);
}

// A token is kept for the whole conversation. `made`: the round in which the last group is known
// to have done the step; of this round, it says how far the last group is (the steps in flight).
void Core::set_token(Conv &c, int32_t step, int32_t token, uint64_t made, bool mine)
{
	auto [it, fresh] = c.ys.try_emplace(step);
	Token &t = it->second;
	if (fresh) {
		t.token = token;
		t.mine = mine;
		t.born = now;
	} else if (t.token != token)
		logf("WRONG: conversation %u step %d: token %d, had %d", c.id, step, token, t.token);
	const bool news = made && made == (uint32_t)c.round && t.made != made;
	if (made > t.made)
		t.made = made;
	if (news) {
		t.mine = mine;
		t.born = now;
		c.top = std::max(c.top, step);
		push_token(c, step);
	}
}

void Core::value_in(Conv &c, const Msg &m)
{
	const Name n = value_name(m.h);
	if (n.kind == V_TOKEN) {
		int32_t tok = NO_TOKEN;
		if (m.data.size() >= 4)
			memcpy(&tok, m.data.data(), 4);
		set_token(c, n.step, tok, m.h.gen, false);
		advance(c);
		return;
	}
	if (n.kind != V_HIDDEN && n.kind != V_PART)
		return;
	// only what this seat takes as input; its own part it computes itself (its state comes of it)
	const int g = lay.group(seat);
	if (n.kind == V_HIDDEN ? (g == 0 || n.at != g - 1) : (n.at < 0 || n.at >= lay.S || lay.group(n.at) != g || n.at == seat))
		return;
	if (!c.has_state || c.vals.count(n))
		return;
	const int k = keep_of(c, n.step, m.h.T);
	if (n.step < c.done - k || n.step > c.done + k + 1)	// R3: the window
		return;
	Value v;
	v.data = m.data;
	v.pos = m.h.pos;
	v.T = m.h.T;
	v.final = (m.h.flags & FINAL) != 0;
	v.born = now;
	if (n.kind == V_HIDDEN && v.data.size() >= 8) {
		int32_t M, last;
		memcpy(&M, v.data.data(), 4);
		memcpy(&last, v.data.data() + 4, 4);
		shape_in(c, M, last);
	}
	c.vals[n] = std::move(v);
	advance(c);
}

// R4, asked: the value if this node has it, whoever asks; else its record, with the names
void Core::ask_msg(Conv &c, const Msg &m)
{
	std::vector<Name> names, nots;
	if (!unpack_names(m.data, names))
		return;
	const int src = m.h.src;
	// a value asked for long after this node computed it: its pushes are not arriving (push.cpp)
	auto late = [&](bool mine, uint64_t born, size_t bytes) {
		if (mine && now - born > lay.ns(set.trip_ms) + (uint64_t)bytes * 320)	// + its bytes at 25 Mbit
			c.push_until = now + 2 * lay.ns(set.ask_ms);
	};
	for (const Name &n : names) {
		if (n.kind == V_TOKEN) {
			auto it = c.ys.find(n.step);
			if (it != c.ys.end()) {
				late(it->second.mine, it->second.born, 4);
				answer(src, token_msg(c, n.step, it->second), false);
				continue;
			}
		} else if (n.kind == V_REQ) {
			if (c.has_req) {
				answer(src, request_msg(c), true);
				continue;
			}
		} else {
			auto it = c.vals.find(n);
			if (it != c.vals.end()) {
				late(it->second.mine, it->second.born, it->second.data.size());
				answer(src, value_msg(c, n, it->second), true);
				continue;
			}
		}
		nots.push_back(n);
	}
	if (nots.empty() || src >= lay.N)
		return;
	counter++;
	Msg a = msg(K_RECORD, c.id, c.round);
	a.h.flags = REC_NO;
	a.data = pack_record(record(false), nots);
	answer(src, std::move(a), false);
}

// the values this conversation waits for now
std::vector<Name> Core::wanted(const Conv &c) const
{
	std::vector<Name> out;
	if (!ready || !c.has_state)
		return out;
	const int g = lay.group(seat), k = lay.rank(seat);
	if (c.computing) {
		if (c.sync >= 0)
			for (int kk = 0; kk < lay.P; kk++) {
				const Name n{ V_PART, (uint8_t)c.sync, lay.seat(g, kk), c.step };
				if (kk != k && !c.vals.count(n))
					out.push_back(n);
			}
		return out;
	}
	const int32_t i = c.done + 1;
	if (g > 0) {
		if ((c.last < 0 || i <= c.last) && !c.vals.count(Name{ V_HIDDEN, 0, g - 1, i }))
			out.push_back(Name{ V_HIDDEN, 0, g - 1, i });
		return out;
	}
	if (!c.has_req)
		out.push_back(Name{ V_REQ, 0, 0, 0 });
	else if (i <= c.last) {
		// a generated token's step waits for the token before it. A step held by the steps in
		// flight waits for the last group to have done step i - W in this round: that step's
		// token, made in this round, says so
		const int w = i < c.M ? set.W_seg : set.W;
		auto it = c.ys.find(i - 1);
		if (i >= c.M && (it == c.ys.end() || it->second.token == NO_TOKEN))
			out.push_back(Name{ V_TOKEN, 0, 0, i - 1 });
		else if (i > top(c) + w)
			out.push_back(Name{ V_TOKEN, 0, 0, i - w });
	}
	return out;
}

// does a node on that seat make values of that name
bool Core::makes(int32_t seat_, const Name &n) const
{
	if (seat_ < 0)
		return false;
	switch (n.kind) {
	case V_PART:
		return seat_ == n.at;
	case V_HIDDEN:
		return lay.group(seat_) == n.at;
	case V_TOKEN:
		return lay.last_group(seat_);
	default:
		return false;
	}
}

// Whom to ask for a value. Near: the nodes that make it on the seat it comes to this node from, the
// nodes of this node's own seat, a token's clients. Wide: every node of the group that makes it and
// of the group that takes it.
std::vector<int> Core::targets(const Conv &c, const Name &n, bool wide) const
{
	const int g = lay.group(seat), k = lay.rank(seat);
	std::vector<int> out = wide ? group_holders(g) : holders(seat);
	auto add = [&](std::vector<int> v) { out.insert(out.end(), v.begin(), v.end()); };
	switch (n.kind) {
	case V_PART:
		if (!wide)
			add(holders(n.at));
		break;
	case V_HIDDEN:
		add(wide ? group_holders(n.at) : holders(lay.seat(n.at, k)));
		break;
	case V_TOKEN:
		add(wide ? group_holders(lay.G - 1) : holders(lay.seat(lay.G - 1, k)));
		[[fallthrough]];
	case V_REQ:
		for (const auto &[cl, t] : c.clients)
			if (now - t <= lay.ns(set.gone_ms))
				out.push_back(cl);
		break;
	default:
		break;
	}
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

// A value is at a dead end: of the nodes that make it and can be asked, those with a usable
// state are all beyond that step (at least one), and every other node that can be asked has
// answered too, none with the value. Then nobody has it and nobody will compute it again.
// A token is never at one: a node of the last group whose state is beyond a step has its token
// (the step gave it; a state taken whole comes with the tokens).
bool Core::dead_end(const Conv &c, const Name &n) const
{
	if (n.kind != V_PART && n.kind != V_HIDDEN)
		return false;
	auto it = c.no.find(n);
	if (it == c.no.end())
		return false;
	bool passed = false;
	for (int x : targets(c, n, true)) {
		if (x >= lay.N || !there(x))
			continue;
		auto a = it->second.find(x);
		if (a == it->second.end())
			return false;
		if (!makes(dir[x].seat, n))
			continue;
		if (a->second == PASSED)
			passed = true;
		else if (a->second != NO_HOPE)
			return false;
	}
	return passed;
}

void Core::ask(Conv &c)
{
	std::map<int, std::vector<Name>> by;
	for (const Name &n : c.block)
		for (int x : targets(c, n, c.wide || n.kind == V_REQ))
			by[x].push_back(n);
	for (auto &[x, names] : by) {
		Msg m = msg(K_ASK, c.id, c.round);
		m.data = pack_names(names);
		ask_to(x, std::move(m));
	}
	c.t_asked = now;
	if (c.wide && !c.t_wide)
		c.t_wide = now;
}

// R3: the values of the last K steps stay (a prompt's segments: K_seg)
void Core::trim(Conv &c)
{
	uint64_t all = 0;	// what is kept, at its most (for the drill: the nodes' memory decides K and the segment length)
	for (const auto &[k, cc] : convs) {
		uint64_t one = 0;
		for (const auto &[n, v] : cc.vals)
			one += v.data.size();
		held_most_conv = std::max(held_most_conv, one);
		all += one;
	}
	held_most = std::max(held_most, all);
	for (auto it = c.vals.begin(); it != c.vals.end();)
		if (it->first.step < c.done - keep_of(c, it->first.step, it->second.T))
			it = c.vals.erase(it);
		else
			++it;
}
