// Values: kept (R3), asked for by name (R4), given to whoever asks.
//
// A node keeps what it made: each sync's sum and what its group hands on, for the last K steps. A
// sync's parts are needed only for their sum, so once a node has the sum it keeps that and not the
// parts, and gives it to whoever asks for one of them. What a node takes (the group before's
// output, the other seats' parts) it keeps until it has used it.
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

#include "swarm/core/core.h"

int Core::keep_of(const Conv &c, int32_t step, int T) const
{
	const bool segment = c.M >= 0 ? step < c.M : T > 1;
	return segment ? set.K_seg : set.K;
}

Msg Core::value_msg(const Conv &c, const Name &n, const Value &v) const
{
	Msg m = msg(K_VALUE, c.id, c.round);
	set_name(m.h, n, v.final);
	m.h.gen = (uint32_t)(top(c) + 1);	// how far the last group is in this round, as the sender knows
	if ((n.kind == V_PART || n.kind == V_SUM) && c.computing && c.step == n.step)
		m.h.aux = c.nsync;		// M51: how far this node is in that step
	m.h.pos = v.pos;
	m.h.T = v.T;
	m.data = v.data;
	return m;
}

Msg Core::token_msg(const Conv &c, int32_t step, const Token &t) const
{
	Msg m = msg(K_VALUE, c.id, c.round);
	set_name(m.h, Name{ V_TOKEN, 0, 0, step });
	m.h.gen = t.made && t.made == c.round;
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
	if (set.ctx > 0 && (int64_t)r.prompt.size() + r.n_gen - 1 > set.ctx) {	// it would not fit in the state
		if (!c.too_long)
			logf("conversation %u: %zu prompt tokens and %d to generate do not fit in %d positions: not taken", c.id,
			     r.prompt.size(), r.n_gen, set.ctx);
		c.too_long = true;
		return;
	}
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
	const bool news = made && made == c.round && t.made != made;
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
		set_token(c, n.step, tok, m.h.gen ? m.h.round : 0, false);
		advance(c);
		return;
	}
	// A value sent by a node still in an earlier round is not taken: that node drops its state
	// when it hears of this round, so what it sends says nothing of where this round's chain is
	// (F6: a token made in a round is to prove that each seat did the step before in that round).
	if (m.h.round < c.round)
		return;
	if (m.h.gen)
		c.top = std::max(c.top, (int32_t)m.h.gen - 1);
	// only what this seat takes: what the group before hands on; the other seats' parts of its
	// group's syncs (its own part it computes itself: its state comes of it), or their sum
	const int g = lay.group(seat);
	switch (n.kind) {
	case V_HIDDEN:
		if (g == 0 || n.at != g - 1)
			return;
		break;
	case V_PART:
		if (n.at < 0 || n.at >= lay.S || lay.group(n.at) != g || n.at == seat)
			return;
		break;
	case V_SUM:
		if (n.at != g)
			return;
		break;
	default:
		return;
	}
	// M51: how far the sender is in that step: those syncs' values are made
	if (n.kind != V_HIDDEN && m.h.aux > 0 && n.step >= c.told_step) {
		c.told_syncs = n.step > c.told_step ? m.h.aux : std::max(c.told_syncs, m.h.aux);
		c.told_step = n.step;
	}
	if (!c.has_state || c.vals.count(n))
		return;
	const int k = keep_of(c, n.step, m.h.T);
	if (n.step <= c.done || n.step > c.done + k + 1)	// of a step done, nothing is taken
		return;
	if (n.kind == V_HIDDEN) {
		if (c.computing && n.step == c.step)	// the step has its input (a second copy of it)
			return;
	} else {
		const int32_t next = c.computing ? c.step : c.done + 1;
		const int nsync = c.computing ? c.nsync : 0;
		if (n.step == next && n.sync < nsync)	// that sync has its sum here
			return;
		if (n.kind == V_PART) {
			if (c.vals.count(Name{ V_SUM, n.sync, g, n.step }))
				return;
			// A part that came before its sync is kept only while there is room: the next
			// sync's always; of the syncs beyond, Settings::ahead_kb in all. What is not kept
			// is asked for by name when its sync comes.
			if (n.step != next || n.sync != nsync) {
				size_t ahead = m.data.size();
				for (const auto &[o, v] : c.vals)
					if (o.kind == V_PART && o.at != seat && (o.step != next || o.sync != nsync))
						ahead += v.data.size();
				if (ahead > (size_t)set.ahead_kb * 1024)
					return;
			}
		} else	// the sum stands for the parts
			for (int kk = 0; kk < lay.P; kk++)
				if (lay.seat(g, kk) != seat)
					c.vals.erase(Name{ V_PART, n.sync, lay.seat(g, kk), n.step });
	}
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

// R4, asked: the value if this node has it, whoever asks; else its record, with the names. Asked for
// parts of a sync whose sum it has, it gives the sum, once.
void Core::ask_msg(Conv &c, const Msg &m)
{
	std::vector<Name> names, nots;
	std::set<Name> sums;
	if (!unpack_names(m.data, names))
		return;
	const int src = m.h.src;
	// a value asked for long after this node computed it and its push left (M47, L): its pushes are
	// not arriving (push.cpp)
	auto late = [&](bool mine, uint64_t born, size_t bytes) {
		if (mine && now - born > lay.ns(set.trip_ms) + (uint64_t)(bytes * 8e3 / set.trip_mbit)) {
			counts.late += now >= c.push_until && !pushes_by_record(c);	// only what rule L adds
			c.push_until = now + 2 * lay.ns(set.ask_ms);
		}
	};
	auto give = [&](Msg &&a, bool reliable) {
		counts.answered++;
		counts.answered_bytes += a.data.size();
		answer(src, std::move(a), reliable);
	};
	for (const Name &n : names) {
		if (n.kind == V_TOKEN) {
			auto it = c.ys.find(n.step);
			if (it != c.ys.end()) {
				late(it->second.mine, it->second.born, 4);
				give(token_msg(c, n.step, it->second), false);
				continue;
			}
		} else if (n.kind == V_REQ) {
			if (c.has_req) {
				give(request_msg(c), true);
				continue;
			}
		} else if (n.kind == V_SAVE) {
			auto it = saves.find(c.id);
			std::vector<char> data;
			if (it != saves.end() && it->second.count({ n.at, n.step }) && store.save_get(c.id, n.at, n.step, data)) {
				Msg a = msg(K_SAVE, c.id, c.round);
				a.h.to = n.at;
				a.h.step = (uint32_t)n.step;
				a.data = std::move(data);
				counts.saves_answered++;
				counts.saves_answered_bytes += a.data.size();
				answer(src, std::move(a), true);
				continue;
			}
		} else {
			auto it = c.vals.find(n);
			if (it != c.vals.end()) {
				if (in_flight(it->second, src))	// M47, R: neither sent again nor said not to be here
					continue;
				late(it->second.mine, std::max(it->second.born, it->second.out), it->second.data.size());
				give(value_msg(c, n, it->second), true);
				gone_to(it->second, src);
				continue;
			}
			if (n.kind == V_PART && n.at >= 0 && n.at < lay.S) {
				const Name s{ V_SUM, n.sync, lay.group(n.at), n.step };
				it = c.vals.find(s);
				if (it != c.vals.end()) {
					if (n.at == seat)
						late(it->second.mine, std::max(it->second.born, it->second.out), it->second.data.size());
					if (sums.insert(s).second && !in_flight(it->second, src)) {
						give(value_msg(c, s, it->second), true);
						gone_to(it->second, src);
					}
					continue;
				}
			}
		}
		nots.push_back(n);
		if (beyond(c, n))
			nots.back().kind |= NAME_BEYOND;
	}
	if (nots.empty() || src >= lay.N)
		return;
	counts.said_no++;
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
	if (fetching(c))	// the save the round starts from (M45)
		out.push_back(Name{ V_SAVE, 0, seat, fetch_step(c) });
	if (!ready || !c.has_state)
		return out;
	const int g = lay.group(seat), k = lay.rank(seat);
	if (c.computing) {
		if (c.sync >= 0 && !c.vals.count(Name{ V_SUM, (uint8_t)c.sync, g, c.step }))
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
	if (n.kind == V_SAVE)
		return save_holders(n.at);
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

// This node makes such values and its state is beyond the point where it made this one: a step
// done; within the step being computed, a sync that has its sum.
bool Core::beyond(const Conv &c, const Name &n) const
{
	if (!c.has_state || !makes(seat, n))
		return false;
	if (c.done >= n.step)
		return true;
	return n.kind == V_PART && c.computing && c.step == n.step && c.nsync > n.sync;
}

// A value is at a dead end: of the nodes that make it and can be asked, those with a usable
// state are all beyond it (at least one), and every other node that can be asked has
// answered too, none with the value. Then nobody has it and nobody will compute it again.
// A token is never at one: a node of the last group whose state is beyond a step has its token
// (the step gave it; a state taken whole comes with the tokens).
bool Core::dead_end(const Conv &c, const Name &n) const
{
	auto it = c.no.find(n);
	if (n.kind == V_SAVE) {		// every node that can hold it and is there has said it has not
		if (it == c.no.end())
			return false;
		for (int x : targets(c, n, true))
			if (x < lay.N && there(x) && !it->second.count(x))
				return false;
		return true;
	}
	if (n.kind != V_PART && n.kind != V_HIDDEN)
		return false;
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

// M50: a value that has been made in this round already, as this node knows: the last group has
// done its step, or the record of a node of the group that makes it, or of a later group, says that
// node has done the step (a token: the last group makes it). Its pushes are behind it. M51: a part
// of a sync that a node of this group, computing that step, said has its sum: its pushes are behind
// it too (they missed a node that comes to the front of a step that stopped half done, or one its
// pusher did not know of yet: each sync before is waited for otherwise).
bool Core::made(const Conv &c, const Name &n) const
{
	if (n.kind == V_PART && n.step == c.told_step && n.sync < c.told_syncs)
		return true;
	int g;
	if (n.kind == V_PART)
		g = lay.group(n.at);
	else if (n.kind == V_HIDDEN)
		g = n.at;
	else if (n.kind == V_TOKEN)
		g = lay.G - 1;
	else
		return false;
	if (top(c) >= n.step)
		return true;
	for (const auto &[x, p] : c.peers)
		if (p.round == c.round && p.done != NO_STATE && p.done >= n.step && dir[x].seat >= 0 && lay.group(dir[x].seat) >= g)
			return true;
	return false;
}

// What it waits for, looked at whenever that may have changed: the wait counts from when it began.
// Values made long ago are asked for at once (M50): waiting for their pushes is waiting for nothing.
// The rest are asked for after the wait (tick_conv); either is asked for again on the same terms.
void Core::wait_for(Conv &c)
{
	std::vector<Name> w = wanted(c);
	if (w != c.block) {
		c.block = std::move(w);
		unblock(c);
	}
	if (!c.block.empty() && !c.t_asked && !c.wide &&
	    std::all_of(c.block.begin(), c.block.end(), [&](const Name &n) { return made(c, n); })) {
		counts.asks_at_once++;
		ask(c);
	}
}

void Core::ask(Conv &c)
{
	std::map<int, std::vector<Name>> by;
	for (const Name &n : c.block)
		for (int x : targets(c, n, c.wide || n.kind == V_REQ))
			by[x].push_back(n);
	for (auto &[x, names] : by) {
		for (const Name &n : names) {
			counts.asked_parts += n.kind == V_PART || n.kind == V_SUM;
			counts.asked_inputs += n.kind == V_HIDDEN;
			counts.asked_tokens += n.kind == V_TOKEN;
		}
		counts.asks++;
		Msg m = msg(K_ASK, c.id, c.round);
		m.data = pack_names(names);
		ask_to(x, std::move(m));
	}
	c.t_asked = now;
	if (c.wide && !c.t_wide)
		c.t_wide = now;
}

// R3: what this node made in the last K steps stays (a prompt's segments: K_seg): each sync's sum,
// what its group hands on. What it took of a step done goes: the nodes that made it keep it.
void Core::trim(Conv &c)
{
	c.trimmed = top(c);
	const int g = lay.group(seat);
	for (auto it = c.vals.begin(); it != c.vals.end();) {
		const Name &n = it->first;
		const bool made = n.kind == V_SUM || (n.kind == V_HIDDEN && n.at == g);
		if (made ? n.step <= top(c) - keep_of(c, n.step, it->second.T) : n.step <= c.done)
			it = c.vals.erase(it);
		else
			++it;
	}
}

// the bytes of values this node has, at their most: at a step's end, and when a sync's parts are
// all in (for the drill: the nodes' memory decides K and the segment length)
void Core::measure()
{
	uint64_t all = 0;
	int pre = 0;
	for (const auto &[k, cc] : convs) {
		uint64_t one = 0;
		bool in_prompt = cc.computing && cc.step < cc.M;
		for (const auto &[n, v] : cc.vals) {
			one += v.data.size();
			in_prompt |= n.step < cc.M;
		}
		pre += in_prompt;
		held_most_conv = std::max(held_most_conv, one);
		all += one;
	}
	held_most = std::max(held_most, all);
	held_now = all;
	pre_most = std::max(pre_most, pre);
}
