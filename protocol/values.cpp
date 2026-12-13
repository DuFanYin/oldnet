// Values: kept (R3), pulled by name (R4), given to whoever pulls them.
//
// A node keeps what it made: each all-reduce's sum and what its stage hands on, for steps_kept steps. An
// all-reduce's partial sums are needed only for their sum, so once a node has the sum it keeps that and not the
// partial sums, and gives it to whoever pulls one of them. What a node takes (the stage before's
// output, the other shards' partial sums) it keeps until it has used it.
//
// A value larger than a datagram comes in pieces (pieces.h), pushed or pulled. A node that lacks a value
// it needs judges what is lost by what comes, not by how long it waited. A missing piece before one that came is
// lost (a node sends a value's pieces in order, and they keep it on the way). The pieces missing after every one
// that came may be on their way behind other values (a link that queues delivers late, not never): they are lost
// once its link has been quiet for Settings::quiet_ms. Those lost it pulls, by a bitmap, from one node that has
// the value (the first of ask_order), then from the next if that one gives none. A value of which nothing came may
// not be made yet: it is asked about at once when it is known to be made, else after the wait
// (Settings::quiet_ms for a partial sum, wait_in_ms for the rest), busy link or not; the question is answered
// with the value when it fits a datagram, else with the record, saying the node has it (its pieces are then
// pulled from one node, once the link is quiet) or that it is on its way. So a pull adds to a link only what was
// lost, once.
//
// It asks the nodes near it that can have it: those that make it on the shard it comes from, the nodes of
// its own shard (which take the same inputs), and for a token the request's clients. A node pulled from
// gives the value if it has it, whoever pulls; if not, it answers with its record. When none of the nodes
// near by that make the value gives hope (it is not there, or its record says it is beyond that step or has no
// usable state), the node asks everyone who can have it: the whole stage that makes it and the whole stage
// that takes it. It asks again each time twice as long after the last, up to once a poll period
// (tick_request). From their records it can tell when the value is at a dead end: nobody has it and nobody
// will compute it again.
#include <algorithm>

#include "protocol/node.h"

int NodeProtocol::keep_of(const RequestState &c, int32_t step, int T) const
{
	const bool chunk = c.known.M >= 0 ? step < c.known.M : T > 1;
	return chunk ? set.chunks_kept : set.steps_kept;
}

Msg NodeProtocol::value_msg(const RequestState &c, const Name &n, const Value &v) const
{
	Msg m = msg(K_VALUE, c.id, c.attempt);
	set_name(m.h, n, v.final, v.again);
	m.h.aux2 = (uint32_t)(top(c) + 1);	// how far the last stage is in this attempt, as the sender knows
	if ((n.kind == V_PARTIAL || n.kind == V_SUM) && c.computing.on && c.computing.step == n.step)
		m.h.aux = c.computing.allreduces_done;		// how far this node is in that step
	m.h.pos = v.pos;
	m.h.T = v.T;
	m.data = v.data;
	return m;
}

Msg NodeProtocol::token_msg(const RequestState &c, int32_t step, const Token &t) const
{
	Msg m = msg(K_VALUE, c.id, c.attempt);
	set_name(m.h, Name{ V_TOKEN, 0, 0, step });
	m.h.aux2 = t.made && t.made == c.attempt;
	if (t.token != NO_TOKEN) {
		m.data.resize(4);
		memcpy(m.data.data(), &t.token, 4);
	}
	return m;
}

// the request as this node has it, with the generated tokens it has from the first on
Msg NodeProtocol::request_msg(const RequestState &c) const
{
	Request r = c.known.req;
	r.have.clear();
	for (int32_t s = c.known.M - 1;; s++) {
		auto it = c.kept.ys.find(s);
		if (it == c.kept.ys.end() || it->second.token == NO_TOKEN)
			break;
		r.have.push_back(it->second.token);
	}
	Msg m = msg(K_REQUEST, c.id, c.attempt);
	m.data = pack_request(r);
	return m;
}

// The prompt's steps and the last step are part of the request: the same for every node and for the
// whole request. A node learns them once, from the request or from a node that knows them (in
// a value handed on, in a snapshot). A sender that does not know them takes nothing away, and two
// who know must agree.
void NodeProtocol::shape_in(RequestState &c, int32_t M, int32_t last)
{
	if (M < 1)
		return;
	if (c.known.M < 1) {
		c.known.M = M;
		c.known.last = last;
	} else if (c.known.M != M || c.known.last != last)
		logf("WRONG: request %u: %d steps of prompt and last step %d, had %d and %d", c.id, M, last, c.known.M, c.known.last);
}

void NodeProtocol::request_in(RequestState &c, const Msg &m)
{
	Request r;
	if (!unpack_request(m.data, r) || r.n_gen < 1 || r.prompt.empty())
		return;
	if (set.ctx > 0 && (int64_t)r.prompt.size() + r.n_gen - 1 > set.ctx) {	// it would not fit in the state
		if (!c.known.too_long)
			logf("request %u: %zu prompt tokens and %d to generate do not fit in %d positions: not taken", c.id,
			     r.prompt.size(), r.n_gen, set.ctx);
		c.known.too_long = true;
		return;
	}
	if (!c.known.has_req) {
		c.known.div = Division((int)r.prompt.size(), r.chunk_len);
		shape_in(c, c.known.div.M(), c.known.div.M() + r.n_gen - 2);
		c.known.req = std::move(r);
		c.known.has_req = true;
	} else
		c.known.req.have = std::move(r.have);
	for (size_t t = 0; t < c.known.req.have.size(); t++)
		set_token(c, c.known.M - 1 + (int32_t)t, c.known.req.have[t], 0, false);
	c.known.req.have.clear();
	advance(c);
}

// A token is kept for the whole request. `made`: the attempt in which the last stage is known
// to have done the step; of this attempt, it says how far the last stage is (the steps in flight).
void NodeProtocol::set_token(RequestState &c, int32_t step, int32_t token, uint64_t made, bool mine)
{
	auto [it, fresh] = c.kept.ys.try_emplace(step);
	Token &t = it->second;
	if (fresh) {
		t.token = token;
		t.mine = mine;
		t.born = now;
	} else if (t.token != token)
		logf("WRONG: request %u step %d: token %d, had %d", c.id, step, token, t.token);
	const bool news = made && made == c.attempt && t.made != made;
	if (made > t.made)
		t.made = made;
	if (news) {
		t.mine = mine;
		t.born = now;
		c.heard.top = std::max(c.heard.top, step);
		push_token(c, step);
	}
}

// a piece of what the stage before hands on that says when the rest will have left its sender (send_in_turn)
void NodeProtocol::on_its_way(Coming &k, const Name &n, const Msg &m) const
{
	if (n.kind == V_HIDDEN && m.h.aux > 0)
		k.until = std::max(k.until, now + (uint64_t)(m.h.aux - 1) * 1000000);
}

void NodeProtocol::value_in(RequestState &c, Msg &&m)
{
	const Name n = value_name(m.h);
	if (n.kind == V_TOKEN) {
		int32_t tok = NO_TOKEN;
		if (m.data.size() >= 4)
			memcpy(&tok, m.data.data(), 4);
		set_token(c, n.step, tok, m.h.aux2 ? m.h.attempt : 0, false);
		advance(c);
		return;
	}
	// A value sent by a node still in an earlier attempt is not taken: that node drops its state
	// when it hears of this attempt, so what it sends says nothing of where this attempt's chain is
	// (a token made in an attempt is to prove that each shard did the step before in that attempt).
	if (m.h.attempt < c.attempt)
		return;
	if (m.h.aux2)
		c.heard.top = std::max(c.heard.top, (int32_t)m.h.aux2 - 1);
	// only what this shard takes: what the stage before hands on; the other shards' partial sums of its
	// stage's all-reduces (its own partial sum it computes itself: its state comes of it), or their sum
	const int g = lay.stage(shard);
	switch (n.kind) {
	case V_HIDDEN:
		if (g == 0 || n.at != g - 1)
			return;
		break;
	case V_PARTIAL:
		if (n.at < 0 || n.at >= lay.S || lay.stage(n.at) != g || n.at == shard)
			return;
		break;
	case V_SUM:
		if (n.at != g)
			return;
		break;
	default:
		return;
	}
	// how far the sender is in that step: those all-reduces' values are made
	if (n.kind != V_HIDDEN && m.h.aux > 0 && n.step >= c.heard.told_step) {
		c.heard.told_allreduces = n.step > c.heard.told_step ? m.h.aux : std::max(c.heard.told_allreduces, m.h.aux);
		c.heard.told_step = n.step;
	}
	if (!takes(c, n, m))
		return;
	if (m.h.part) {		// a piece: the value once its last missing piece is in
		auto [k, fresh] = c.kept.coming.try_emplace(n);
		const int passed = k->second.passed();
		auto newly_lost = [&] {	// pieces it now knows lost: pulled at once
			for (int i = std::max(passed, 0), p = k->second.passed(); i < p; i++)
				if (k->second.got[i].empty())
					return true;
			return false;
		};
		switch (k->second.add(now, m.h.src, m, (size_t)set.datagram_max)) {
		case Coming::WRONG:
			counts.pieces_wrong++;
			if (fresh)
				c.kept.coming.erase(k);
			return;
		case Coming::AGAIN:
			counts.pieces_again++;
			on_its_way(k->second, n, m);
			if (newly_lost())
				pull_pieces(c);
			return;
		case Coming::NEW:
			on_its_way(k->second, n, m);
			if (newly_lost())
				pull_pieces(c);
			return;
		case Coming::WHOLE:
			break;
		}
		m.data = k->second.whole();
		m.h.part = 0;
		c.kept.coming.erase(k);
		counts.pieces_whole++;
	} else
		c.kept.coming.erase(n);
	if (n.kind == V_SUM)		// the sum stands for the partial sums
		for (int kk = 0; kk < lay.P; kk++)
			if (lay.shard(g, kk) != shard) {
				c.kept.vals.erase(Name{ V_PARTIAL, n.allreduce, lay.shard(g, kk), n.step });
				c.kept.coming.erase(Name{ V_PARTIAL, n.allreduce, lay.shard(g, kk), n.step });
			}
	Value v;
	v.data = std::move(m.data);
	v.pos = m.h.pos;
	v.T = m.h.T;
	v.final = (m.h.flags & FINAL) != 0;
	v.again = (m.h.flags & AGAIN) != 0;
	v.born = now;
	if (n.kind == V_HIDDEN && v.data.size() >= 8) {
		int32_t M, last;
		memcpy(&M, v.data.data(), 4);
		memcpy(&last, v.data.data() + 4, 4);
		shape_in(c, M, last);
	}
	c.kept.vals[n] = std::move(v);
	advance(c);
}

// Does this node take the value (or a piece of it) now: it holds the state, does not have it, and it is of a
// step to come, not one done (nor, within the step being computed, of an all-reduce that has its sum).
bool NodeProtocol::takes(const RequestState &c, const Name &n, const Msg &m) const
{
	if (!c.state.held || c.kept.vals.count(n))
		return false;
	const int g = lay.stage(shard);
	const int k = keep_of(c, n.step, m.h.T);
	if (n.step <= c.state.done || n.step > c.state.done + k + 1)	// of a step done, nothing is taken
		return false;
	if (n.kind == V_HIDDEN)
		return !(c.computing.on && n.step == c.computing.step);	// the step has its input (a second copy of it)
	const int32_t next = c.computing.on ? c.computing.step : c.state.done + 1;
	const int allreduces_done = c.computing.on ? c.computing.allreduces_done : 0;
	if (n.step == next && n.allreduce < allreduces_done)	// that all-reduce has its sum here
		return false;
	if (n.kind != V_PARTIAL)
		return true;
	if (c.kept.vals.count(Name{ V_SUM, n.allreduce, g, n.step }))
		return false;
	// A partial sum that came before its all-reduce is kept only while there is room: the next
	// all-reduce's always; of the all-reduces beyond, Settings::ahead_kb in all, those coming in pieces at
	// their whole size, a value let in for its first piece. What is not kept is pulled by name when its
	// all-reduce comes.
	if ((n.step == next && n.allreduce == allreduces_done) || c.kept.coming.count(n))
		return true;
	auto ahead = [&](const Name &o) { return o.kind == V_PARTIAL && o.at != shard && (o.step != next || o.allreduce != allreduces_done); };
	size_t bytes = m.h.part ? (size_t)(m.h.part >> 16) * (size_t)set.datagram_max : m.data.size();
	for (const auto &[o, v] : c.kept.vals)
		if (ahead(o))
			bytes += v.data.size();
	for (const auto &[o, k2] : c.kept.coming)
		if (ahead(o))
			bytes += k2.got.size() * (size_t)set.datagram_max;
	return bytes <= (size_t)set.ahead_kb * 1024;
}

// R4, pulled: the value if this node has it, whoever pulls; else its record, with the names. Pulled
// partial sums of an all-reduce whose sum it has, it gives the sum, once. A value asked about (WANT_ASK) that
// is larger than a datagram is not given: the record says the node has it (NAME_HAVE), and the node that asked
// pulls its pieces from one node. A value on its way to the node that pulls (it has not left this node's link
// yet) is not sent again: the record says so (NAME_COMING).
void NodeProtocol::pull_msg(RequestState &c, const Msg &m)
{
	std::vector<Want> wants;
	std::vector<Name> nots;
	std::set<Name> sums;
	if (!unpack_wants(m.data, wants))
		return;
	const int src = m.h.src;
	const int32_t waited = m.h.aux > 0 ? m.h.aux - 1 : -1;	// how long the node that pulls has waited (-1: not said)
	auto give = [&](Msg &&a, bool reliable) {
		counts.answered++;
		counts.answered_bytes += a.data.size();
		answer(src, std::move(a), reliable);
	};
	// a value this node has, as w wants it. Of one it made, pulled by a node that had none of it: rule L's
	// evidence, if that node waited for it since before the value should have come (late)
	auto give_value = [&](const Want &w, const Name &vn, Value &v, bool made_here) {
		Name said = w.name;
		const bool fits = v.data.size() <= (size_t)set.datagram_max;
		if (made_here && v.mine && (w.how == WANT_ALL || (w.how == WANT_ASK && fits)))
			late(c, src, std::max(v.born, v.out), v.data.size(), waited, sent_there(v, src));
		if (in_flight(v, src))
			said.kind |= NAME_COMING;
		else if (w.how == WANT_ASK && !fits)
			said.kind |= NAME_HAVE;
		else {
			Msg a = value_msg(c, vn, v);
			counts.answered++;
			if (via >= 0 || src >= lay.N) {		// passed on by another node: whole, reliably
				counts.answered_bytes += a.data.size();
				answer(src, std::move(a), true);
			} else {
				// in pieces straight to the node that pulled; across a one-way fault (relay_due: what goes
				// straight may not arrive) through others too, whole, as any answer goes (answer_via)
				if (set.relay_heard && relay_due_to(src))
					for (int r : relays(src, set.relays))
						to(r, relay_wrap(msg(K_RELAY), src, a), true);
				const Want *these = w.how == WANT_THESE && vn == w.name ? &w : nullptr;
				size_t pieces = 0;
				const size_t bytes = send_pieces(src, a, these, &pieces);
				counts.answered_bytes += bytes;
				if (these) {
					counts.repaired += pieces;
					counts.repaired_bytes += bytes;
				} else if (vn.kind == V_PARTIAL || vn.kind == V_SUM)
					counts.partials_whole_bytes += bytes;
			}
			gone_to(v, src);
			return;
		}
		nots.push_back(said);
	};
	// D3: a checkpoint it has that goes later (being read, or on its way): its record says it is there,
	// so that the node pulling it, which may not have heard of it (it does not store the node's shard: it
	// is not near), does not take it for gone and that checkpoint for a dead end
	bool coming = false;
	for (const Want &w : wants) {
		const Name &n = w.name;
		if (n.kind == V_TOKEN) {
			auto it = c.kept.ys.find(n.step);
			if (it != c.kept.ys.end()) {
				if (it->second.mine)
					late(c, src, it->second.born, 4, waited, pushes_by_record(c));
				give(token_msg(c, n.step, it->second), false);
				continue;
			}
		} else if (n.kind == V_REQ) {
			if (c.known.has_req) {
				give(request_msg(c), true);
				continue;
			}
		} else if (n.kind == V_CHECKPOINT) {
			if (give_checkpoint(c, n, src)) {	// checkpoints.cpp
				coming = true;
				continue;
			}
		} else {
			// a partial sum whose all-reduce's sum this node has: wanted by piece, its pieces (the node that
			// pulls has the rest of it), when this node has it still (its own: summed); wanted whole or asked
			// about, the sum, once for all of the all-reduce's partial sums wanted
			const bool partial = n.kind == V_PARTIAL && n.at >= 0 && n.at < lay.S;
			const Name s{ V_SUM, n.allreduce, partial ? lay.stage(n.at) : 0, n.step };
			const bool by_sum = partial && (w.how != WANT_THESE || !c.kept.vals.count(n)) && c.kept.vals.count(s);
			auto it = c.kept.vals.find(n);
			if (it != c.kept.vals.end() && !by_sum) {
				give_value(w, n, it->second, true);
				continue;
			}
			if (partial) {
				it = c.kept.vals.find(s);
				if (it != c.kept.vals.end()) {
					if (sums.insert(s).second)
						give_value(w, s, it->second, n.at == shard);
					else if (n.at == shard && it->second.mine && w.how == WANT_ALL)
						late(c, src, std::max(it->second.born, it->second.out), it->second.data.size(), waited,
						     sent_there(it->second, src));
					continue;
				}
			}
		}
		nots.push_back(n);
		if (beyond(c, n))
			nots.back().kind |= NAME_BEYOND;
	}
	if ((nots.empty() && !coming) || src >= lay.N)
		return;
	counts.said_no += !nots.empty();
	counter++;
	Msg a = msg(K_RECORD, c.id, c.attempt);
	a.h.flags = REC_NO;
	a.h.aux = (int32_t)std::min<uint64_t>((up_free > now ? up_free - now : 0) / 1000000 + 1, INT32_MAX);	// NAME_COMING: how long
	a.data = pack_record(record(false), nots);
	answer(src, std::move(a), false);
}

// the values this request waits for now
std::vector<Name> NodeProtocol::wanted(const RequestState &c) const
{
	std::vector<Name> out;
	if (fetching(c))	// C6: the checkpoint it takes
		out.push_back(Name{ V_CHECKPOINT, 0, shard, best_source(c).step });
	if (!ready || !c.state.held)
		return out;
	const int g = lay.stage(shard), k = lay.rank(shard);
	if (c.computing.on) {
		if (c.computing.allreduce >= 0 && c.computing.adding != c.computing.allreduce &&
		    !c.kept.vals.count(Name{ V_SUM, (uint8_t)c.computing.allreduce, g, c.computing.step }))
			for (int kk = 0; kk < lay.P; kk++) {
				const Name n{ V_PARTIAL, (uint8_t)c.computing.allreduce, lay.shard(g, kk), c.computing.step };
				if (kk != k && !c.kept.vals.count(n))
					out.push_back(n);
			}
		return out;
	}
	const int32_t i = c.state.done + 1;
	if (g > 0) {
		if ((c.known.last < 0 || i <= c.known.last) && !c.kept.vals.count(Name{ V_HIDDEN, 0, g - 1, i }))
			out.push_back(Name{ V_HIDDEN, 0, g - 1, i });
		return out;
	}
	if (!c.known.has_req)
		out.push_back(Name{ V_REQ, 0, 0, 0 });
	else if (i <= c.known.last) {
		// a generated token's step waits for the token before it. A step held by the steps in
		// flight waits for the last stage to have done step i - steps_in_flight in this attempt:
		// that step's token, made in this attempt, says so
		const int w = in_flight_at(c, i);
		auto it = c.kept.ys.find(i - 1);
		if (i >= c.known.M && (it == c.kept.ys.end() || it->second.token == NO_TOKEN))
			out.push_back(Name{ V_TOKEN, 0, 0, i - 1 });
		else if (i > top(c) + w)
			out.push_back(Name{ V_TOKEN, 0, 0, i - w });
	}
	return out;
}

// does a node on that shard make values of that name
bool NodeProtocol::makes(int32_t shard_, const Name &n) const
{
	if (shard_ < 0)
		return false;
	switch (n.kind) {
	case V_PARTIAL:
		return shard_ == n.at;
	case V_HIDDEN:
		return lay.stage(shard_) == n.at;
	case V_TOKEN:
		return lay.last_stage(shard_);
	default:
		return false;
	}
}

// Whom to pull a value from. Near: the nodes that make it on the shard it comes to this node from, the
// nodes of this node's own shard, a token's clients. Wide: every node of the stage that makes it and
// of the stage that takes it.
std::vector<int> NodeProtocol::targets(const RequestState &c, const Name &n, bool wide) const
{
	const int g = lay.stage(shard), k = lay.rank(shard);
	if (n.kind == V_CHECKPOINT)	// D2: the holders, near or wide
		return checkpoint_holders(c, n);
	std::vector<int> out = wide ? directory.stage_holders(g) : directory.holders(shard);
	auto add = [&](const std::vector<int> &v) { out.insert(out.end(), v.begin(), v.end()); };
	switch (n.kind) {
	case V_PARTIAL:
		if (!wide)
			add(directory.holders(n.at));
		break;
	case V_HIDDEN:
		add(wide ? directory.stage_holders(n.at) : directory.holders(lay.shard(n.at, k)));
		break;
	case V_TOKEN:
		add(wide ? directory.stage_holders(lay.G - 1) : directory.holders(lay.shard(lay.G - 1, k)));
		[[fallthrough]];
	case V_REQ:
		for (const auto &[cl, t] : c.clients.heard)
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
// done; within the step being computed, an all-reduce that has its sum.
bool NodeProtocol::beyond(const RequestState &c, const Name &n) const
{
	if (!c.state.held || !makes(shard, n))
		return false;
	if (c.state.done >= n.step)
		return true;
	return n.kind == V_PARTIAL && c.computing.on && c.computing.step == n.step && c.computing.allreduces_done > n.allreduce;
}

// A value is at a dead end: of the nodes that make it and can be pulled from, those with a
// usable state are all beyond it (at least one), and every other node that can be has
// answered too, none with the value. Then nobody has it and nobody will compute it again.
// A token is never at one: a node of the last stage whose state is beyond a step has its token
// (the step gave it; a state taken whole comes with the tokens).
bool NodeProtocol::dead_end(const RequestState &c, const Name &n) const
{
	if (n.kind == V_CHECKPOINT)	// every holder that is there has said it has not (checkpoints.cpp)
		return checkpoint_dead_end(c, n);
	auto it = c.wait.no.find(n);
	if (n.kind != V_PARTIAL && n.kind != V_HIDDEN)
		return false;
	if (it == c.wait.no.end())
		return false;
	bool passed = false;
	for (int x : targets(c, n, true)) {
		if (x >= lay.N || !there(x))
			continue;
		auto a = it->second.find(x);
		if (a == it->second.end() || a->second == HAS || a->second == COMING)
			return false;
		if (!makes(directory[x].shard, n))
			continue;
		if (a->second == PASSED)
			passed = true;
		else if (a->second != NO_HOPE)
			return false;
	}
	return passed;
}

// A value that has been made in this attempt already, as this node knows: the last stage has
// done its step, or the record of a node of the stage that makes it, or of a later stage, says that
// node has done the step (a token: the last stage makes it). Its pushes are behind it. A partial sum
// of an all-reduce that a node of this stage, computing that step, said has its sum: its pushes are behind
// it too (they missed a node that comes to the front of a step that stopped half done, or one its
// pusher did not know of yet: each all-reduce before is waited for otherwise). And this stage's input of a
// step whose all-reduce a node of this stage told of: that node had it.
bool NodeProtocol::made(const RequestState &c, const Name &n) const
{
	if (n.kind == V_PARTIAL && n.step == c.heard.told_step && n.allreduce < c.heard.told_allreduces)
		return true;
	// a node of this stage told of an all-reduce of step s: it had the stage's input of step s (at stage 0, the
	// token of step s - 1)
	const int32_t g0 = shard >= 0 ? lay.stage(shard) : -1;
	if ((n.kind == V_TOKEN && g0 == 0 && n.step < c.heard.told_step) ||
	    (n.kind == V_HIDDEN && g0 > 0 && n.at == g0 - 1 && n.step <= c.heard.told_step))
		return true;
	int g;
	if (n.kind == V_PARTIAL)
		g = lay.stage(n.at);
	else if (n.kind == V_HIDDEN)
		g = n.at;
	else if (n.kind == V_TOKEN)
		g = lay.G - 1;
	else
		return false;
	if (top(c) >= n.step)
		return true;
	for (const auto &[x, p] : c.heard.peers)
		if (p.attempt == c.attempt && p.done != NO_STATE && p.done >= n.step && directory[x].shard >= 0 &&
		    lay.stage(directory[x].shard) >= g)
			return true;
	return false;
}

// What it waits for, looked at whenever that may have changed: the wait counts from when it began.
// Values known to be made of which nothing came are asked about at once, and once more when that becomes known
// after they were asked about: waiting for their pushes, or for the next question, is waiting for nothing (a
// question adds to no link more than a datagram). The rest are asked about after the wait (tick_request); either
// again on the same terms.
void NodeProtocol::wait_for(RequestState &c)
{
	std::vector<Name> w = wanted(c);
	if (w != c.wait.block) {
		// a state that cannot go on still cannot while what it waits for of its step is the same: only the
		// checkpoint it would take instead changed (C6)
		auto of_step = [](std::vector<Name> v) {
			std::erase_if(v, [](const Name &n) { return n.kind == V_CHECKPOINT; });
			return v;
		};
		const bool stuck = c.wait.stuck && of_step(w) == of_step(c.wait.block);
		c.wait.block = std::move(w);
		unblock(c);
		c.wait.stuck = stuck;
	}
	if (!c.wait.block.empty() && !c.wait.asked_made && !c.wait.wide && all_made(c)) {
		counts.pulls_at_once++;
		c.wait.asked_made = true;
		c.wait.gap = std::max(c.wait.gap, wait_of(c.wait.block[0]));
		pull(c);
	}
}

// every value waited for is known to be made, and nothing of it came
bool NodeProtocol::all_made(const RequestState &c) const
{
	return std::all_of(c.wait.block.begin(), c.wait.block.end(),
			   [&](const Name &n) { return made(c, n) && !c.kept.coming.count(pulled_as(c, n)); });
}

// How long a value of which nothing came is waited for before it is asked about, unless known to be made: a
// partial sum, Settings::quiet_ms (the stage's nodes come to an all-reduce at about the same time); a
// stage's input, a token, a checkpoint, Settings::wait_in_ms (the stage before computes a whole step meanwhile)
uint64_t NodeProtocol::wait_of(const Name &n) const
{
	return lay.ns(n.kind == V_PARTIAL || n.kind == V_SUM ? set.quiet_ms : set.wait_in_ms);
}

// The values waited for of which nothing came, and that no node said it has: asked about (WANT_ASK), from
// the nodes near by that can have them, or from everyone (wide). A value that fits a datagram comes in
// answer; of a larger one the answers say who has it, and its pieces are pulled from one (pull_pieces).
void NodeProtocol::pull(RequestState &c)
{
	std::map<int, std::vector<Want>> by;
	for (const Name &n : c.wait.block) {
		if (c.kept.coming.count(pulled_as(c, n)))
			continue;
		auto no = c.wait.no.find(n);
		if (no != c.wait.no.end() && std::any_of(no->second.begin(), no->second.end(), [](const auto &a) { return a.second == HAS; }))
			continue;
		if (auto cu = c.wait.coming_until.find(n); cu != c.wait.coming_until.end() && now < cu->second)
			continue;
		Want w;
		w.name = n;
		for (int x : n.kind == V_CHECKPOINT ? checkpoint_asked(c, n) : targets(c, n, c.wait.wide || n.kind == V_REQ))
			by[x].push_back(w);
	}
	const uint64_t waited = (now - c.wait.t_block) / 1000000;
	for (auto &[x, wants] : by) {
		for (const Want &w : wants) {
			counts.pulled_partials += w.name.kind == V_PARTIAL || w.name.kind == V_SUM;
			counts.pulled_inputs += w.name.kind == V_HIDDEN;
			counts.pulled_tokens += w.name.kind == V_TOKEN;
			counts.asked++;
		}
		counts.pulls++;
		Msg m = msg(K_PULL, c.id, c.attempt);
		m.h.aux = (int32_t)std::min<uint64_t>(waited, INT32_MAX - 1) + 1;
		m.data = pack_wants(wants);
		c.wait.pulled_at[x] = now;
		ask_to(x, std::move(m));
	}
	c.wait.t_pulled = now;
	if (c.wait.wide && !c.wait.t_wide)
		c.wait.t_wide = now;
}

// The values waited for of which pieces came, or that a node said it has, and the values coming in pieces that
// are not waited for yet (what the stage before hands on comes while this node computes the step before: a piece
// of it lost is pulled now, not once this node comes to wait for it, a round trip later): what is missing of each
// is pulled from one node, the first of ask_order; at once the pieces known lost (Coming::lost), the others once the link
// has been quiet for Settings::quiet_ms (and, of a value whose first piece said when the rest would have left its
// sender, after that). Pieces came of it from that node since, the rest from it again; none came, from the next
// (a value pulled whole: from the same node once more first), and a node that gave none is asked again only once
// every node that can have it was.
void NodeProtocol::pull_pieces(RequestState &c)
{
	const bool all = quiet();
	const uint64_t q = lay.ns(set.quiet_ms);
	const uint64_t waited = (now - c.wait.t_block) / 1000000;
	std::set<Name> pulled;
	std::map<int, std::vector<Want>> by;	// one pull to each node
	std::vector<Name> names = c.wait.block;
	for (const auto &[t, k] : c.kept.coming)
		names.push_back(t);
	for (const Name &n : names) {
		if (n.kind != V_PARTIAL && n.kind != V_HIDDEN && n.kind != V_SUM)
			continue;
		const Name t = pulled_as(c, n);
		if (!pulled.insert(t).second)
			continue;
		if (auto cu = c.wait.coming_until.find(n); cu != c.wait.coming_until.end() && now < cu->second)
			continue;	// on its way from a node, by what it said: waited for
		auto k = c.kept.coming.find(t);
		auto no = c.wait.no.find(n);
		auto has = [&](int x) {
			if (k != c.kept.coming.end() && k->second.from.count(x))
				return 2;
			if (no != c.wait.no.end()) {
				auto a = no->second.find(x);
				if (a != no->second.end() && (a->second == HAS || a->second == COMING))
					return 2;
			}
			return has_by_evidence(c, n, x) ? 1 : 0;
		};
		bool said = false;
		if (no != c.wait.no.end())
			for (const auto &[x, a] : no->second)
				said = said || a == HAS;
		if (k == c.kept.coming.end() && !said)
			continue;
		// the rest of it said to be on its way from its sender (send_in_turn): only what is known lost
		const bool rest = all && (k == c.kept.coming.end() || now >= k->second.until + q);
		if (!rest && (k == c.kept.coming.end() || !k->second.lost()))
			continue;
		const int missing = k == c.kept.coming.end() ? INT32_MAX : k->second.missing;
		RequestState::Wait::From &f = c.wait.from[t];
		bool same = false;	// from the node pulled from once more
		if (f.node >= 0) {
			// pulled lately: its pieces may not have begun to come. They begin when what that node sends before
			// them has gone, which this node cannot see: it waits quiet_ms, and as long as that node's last
			// answer to a question took (what it sent before then).
			auto in = c.wait.answered_in.find(f.node);
			const uint64_t wait = (f.again && missing == INT32_MAX ? lay.ns(set.wait_in_ms) : q) +
					      (in != c.wait.answered_in.end() ? in->second : 0);
			if (now - f.t < wait)
				continue;
			// None came from it. Of a value nothing of which had come (pulled whole), the pull may have been
			// lost: from that node once more, which costs a datagram, not a copy (a node whose answer is still
			// on its link up says that it is coming, and does not send it again). None after that either: the
			// node may be gone, or busy with what it sends before, which another node's whole copy would add
			// to: from the next once it is as late as a value not begun to come (wait_in_ms). Of a value of
			// which pieces came, from the next at once: it is pulled only the pieces missing.
			if (missing >= f.missing) {
				same = missing == INT32_MAX && !f.again;
				if (!same)
					f.tried.insert(f.node);
			}
		}
		std::vector<int> can;
		if (k != c.kept.coming.end())
			for (const auto &[x, h] : k->second.from)
				can.push_back(x);
		if (no != c.wait.no.end())
			for (const auto &[x, a] : no->second)
				if (a == HAS || a == COMING)
					can.push_back(x);
		for (int x : targets(c, n, true))
			can.push_back(x);
		std::sort(can.begin(), can.end());
		can.erase(std::unique(can.begin(), can.end()), can.end());
		std::erase_if(can, [&](int x) { return x == id || x >= lay.N || f.tried.count(x) || (!has(x) && !makes(directory[x].shard, n)); });
		if (can.empty()) {	// every one asked: from the first again
			f.tried.clear();
			f.node = -1;
			f.again = false;
			continue;
		}
		const std::vector<int> order = ask_order(std::move(can), has, [&](int x) { return pushes_by_record(c, x, n.kind == V_HIDDEN); });
		Want w;
		if (k != c.kept.coming.end())
			w = k->second.want(t, !rest);
		else {
			w.name = n;
			w.how = WANT_ALL;
		}
		same = same && std::find(order.begin(), order.end(), f.node) != order.end();
		f.again = same;
		if (!same)
			f.node = order[0];
		// partial sums of one all-reduce pulled whole: from one node, in one pull (one that has their sum gives
		// it once for all of them)
		if (!same && w.how == WANT_ALL && n.kind == V_PARTIAL)
			for (int x : order)
				if (has(x) && by.count(x) && std::any_of(by[x].begin(), by[x].end(), [&](const Want &o) {
					    return o.how == WANT_ALL && o.name.kind == V_PARTIAL && o.name.allreduce == n.allreduce && o.name.step == n.step;
				    })) {
					f.node = x;
					break;
				}
		f.t = now;
		f.missing = missing;
		counts.pulled_pieces++;
		counts.pulled_partials += n.kind == V_PARTIAL || n.kind == V_SUM;
		counts.pulled_inputs += n.kind == V_HIDDEN;
		by[f.node].push_back(w);
	}
	for (auto &[x, wants] : by) {
		counts.pulls++;
		Msg m = msg(K_PULL, c.id, c.attempt);
		m.h.aux = (int32_t)std::min<uint64_t>(waited, INT32_MAX - 1) + 1;
		m.data = pack_wants(wants);
		c.wait.pulled_at[x] = now;
		ask_to(x, std::move(m));
	}
}

// what is pulled for value n waited for: a partial sum whose all-reduce's sum is coming in pieces, the sum
Name NodeProtocol::pulled_as(const RequestState &c, const Name &n) const
{
	if (n.kind == V_PARTIAL && n.at >= 0 && n.at < lay.S) {
		const Name s{ V_SUM, n.allreduce, lay.stage(n.at), n.step };
		if (c.kept.coming.count(s))
			return s;
	}
	return n;
}

// Node x has value n by what this node knows of it: x makes such values on a shard of the stage that makes it,
// and its record says it has done that step in this attempt (it keeps what it made: R3)
bool NodeProtocol::has_by_evidence(const RequestState &c, const Name &n, int x) const
{
	if (x >= lay.N || directory[x].shard < 0)
		return false;
	auto p = c.heard.peers.find(x);
	if (p == c.heard.peers.end() || p->second.attempt != c.attempt || p->second.done == NO_STATE)
		return false;
	const int32_t q = directory[x].shard;
	if (n.kind == V_HIDDEN)
		return lay.stage(q) == n.at && p->second.done >= n.step;
	if (n.kind == V_PARTIAL || n.kind == V_SUM)
		return lay.stage(q) == (n.kind == V_SUM ? n.at : lay.stage(n.at)) && p->second.done >= n.step;
	return false;
}

// The one order in which nodes are asked for a thing, one at a time: those that have it by evidence first
// (has: 2, it said so or sent pieces of it; 1, by its record), then those there, then those near (under this
// node's access switch), then those not busy (a node that pushes what its shard makes: its link up carries
// that), then by number
std::vector<int> NodeProtocol::ask_order(std::vector<int> v, const std::function<int(int)> &has, const std::function<bool(int)> &busy) const
{
	auto key = [&](int x) {
		const bool near = switch_of(x) == switch_of(id);
		return std::make_tuple(-has(x), !there(x), !near, busy(x), x);
	};
	std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return key(a) < key(b); });
	return v;
}

// R3: what this node made stays for steps_kept steps (a prompt's chunks: chunks_kept): each all-reduce's
// sum, what its stage hands on, and its own latest partial sum (summed drops it at the next all-reduce's sum: the
// nodes it went to may still pull pieces of it after this node's step is done). What it took of a step done goes:
// the nodes that made it keep it.
void NodeProtocol::trim(RequestState &c)
{
	c.kept.trimmed = top(c);
	const int g = lay.stage(shard);
	for (auto it = c.kept.vals.begin(); it != c.kept.vals.end();) {
		const Name &n = it->first;
		const bool made = n.kind == V_SUM || (n.kind == V_HIDDEN && n.at == g) || (n.kind == V_PARTIAL && n.at == shard);
		if (made ? n.step <= top(c) - keep_of(c, n.step, it->second.T) : n.step <= c.state.done)
			it = c.kept.vals.erase(it);
		else
			++it;
	}
	std::erase_if(c.kept.coming, [&](const auto &k) { return k.first.step <= c.state.done; });
}

// the bytes of values this node has, at their most: at a step's end, and when an all-reduce's partial sums are
// all in (for the simulation: the nodes' memory decides steps_kept and chunk_len)
void NodeProtocol::measure()
{
	uint64_t all = 0;
	int pre = 0;
	for (const auto &[k, cc] : requests) {
		uint64_t one = 0;
		bool in_prompt = cc.computing.on && cc.computing.step < cc.known.M;
		for (const auto &[n, v] : cc.kept.vals) {
			one += v.data.size();
			in_prompt |= n.step < cc.known.M;
		}
		pre += in_prompt;
		counts.held_most_request = std::max(counts.held_most_request, one);
		all += one;
	}
	counts.held_most = std::max(counts.held_most, all);
	counts.held_now = all;
	counts.pre_most = std::max(counts.pre_most, pre);
}
