// Values: kept (R3), pulled by name (R4), given to whoever pulls them.
//
// A node keeps what it made: each all-reduce's sum and what its stage hands on, for steps_kept steps. An
// all-reduce's partial sums are needed only for their sum, so once a node has the sum it keeps that and not the
// partial sums, and gives it to whoever pulls one of them (of partial sums in slices: each slice of the sum, for
// that slice of each). What a node takes (the stage before's output, the other shards' partial sums or their
// slices of its rank, the slices of the sum) it keeps until it has used it.
//
// A value larger than a datagram comes in pieces (pieces.h), pushed or pulled. A node that lacks a value
// it needs judges what is lost by what comes, not by how long it waited. A missing piece before one that came is
// lost (a node sends a value's pieces in order, and they keep it on the way), or, of a value that comes with its
// parity (with_parity), once the parity came, which puts one piece missing together. The pieces missing after every
// one that came may be on their way behind other values (a link that queues delivers late, not never): they are lost
// once its link has been quiet for Settings::quiet_ms. Those lost it pulls, by a bitmap, from one node that has
// the value (the first of ask_order), then from the next if that one gives none. A checkpoint comes in pieces
// too, and what is missing of it is pulled so, from the node it came from (checkpoints.cpp). A value of which
// nothing came may not be made yet, or may be behind what still comes: it is asked about once nothing of what the node waits for,
// nor of the all-reduce it waits in, has come for Settings::quiet_ms, when it is known to be made, else after the
// wait (quiet_ms for a partial sum, wait_in_ms for the rest). It is asked for from one node, which gives it when it
// fits a datagram (an all-reduce's partial sums as one: the sum, or those partial sums); the others asked only
// say, with their record, that they have it (its pieces are then pulled from one node, once the link is quiet) or
// that it is on its way, or that they have not. A value a node has is pulled from it, whatever the value's pusher
// says: its "not yet" shows that the value is not lost, not that it comes soon. So a pull adds to a link only what
// was lost or is late, once.
//
// It asks first the nodes that can have it: those that make it on the shard it comes from, the nodes of
// its own shard (which take the same inputs), and for a token the request's clients. A node pulled from
// gives the value if it has it, whoever pulls (in pieces, and through the node that passed the pull on, if one
// did: relay_pieces); if not, it answers with its record. When none of the nodes
// asked first that make the value gives hope (it is not there, or its record says it is beyond that step or has no
// usable state), the node asks everyone who can have it: the whole stage that makes it and the whole stage
// that takes it. It asks each node again by that node's answers (ask_due): once an answer is overdue, a poll
// period after an answer. From their records it can tell when the value is at a dead end: nobody has it and
// nobody will compute it again.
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
	// how far this node is in that step, of its stage's all-reduces (not of the head's partial sum of a node of another
	// stage: made of the last stage's input, in no step of its own)
	if ((n.kind == V_PARTIAL || n.kind == V_SUM) && sum_stage(n) == lay.stage(shard) && c.computing.on && c.computing.step == n.step)
		m.h.aux = c.computing.allreduces_done;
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
		c.known.steps = RequestSteps((int)r.prompt.size(), r.chunk_len);
		shape_in(c, c.known.steps.M(), c.known.steps.M() + r.n_gen - 2);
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

// a value's first piece that says when the rest will have left its sender (send_in_turn)
void NodeProtocol::on_its_way(Coming &k, const Name &, const Msg &m) const
{
	if ((m.h.flags & IN_TURN) && m.h.aux > 0)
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
	if (n.kind == V_PARTIAL || n.kind == V_SUM)
		counts.allreduce_in_bytes += m.data.size();
	if (m.h.attempt < c.attempt)
		return;
	if (m.h.aux2)
		c.heard.top = std::max(c.heard.top, (int32_t)m.h.aux2 - 1);
	// only what this shard takes: what the stage before hands on (and before the last stage, the last stage's input to
	// the head); the other shards' partial sums of its stage's all-reduces (its own partial sum it computes itself: its
	// state comes of it), or their slices of this node's rank, and at the last stage the head's of the shards whose
	// partner it is; their sum, or its slices
	const int g = lay.stage(shard);
	switch (n.kind) {
	case V_HIDDEN:
		if (!head_input(n) && (g == 0 || n.at != g - 1))
			return;
		break;
	case V_PARTIAL:
		if (n.at < 0 || n.at >= lay.S || sum_stage(n) != g || n.at == shard || (n.slice && n.slice != lay.rank(shard) + 1) ||
		    (head_partial(n) && !lay.last_stage(n.at) && !lay.head_serves(shard, n.at)))
			return;
		break;
	case V_SUM:
		if (n.at != g || n.slice > lay.P)
			return;
		break;
	default:
		return;
	}
	const Name grp = in_group(n);
	c.wait.last_in[grp] = now;
	// a value pulled from that node or asked for from it, or its all-reduce's sum: its answer, as long as it took
	auto asked_it = [&] {
		auto v = c.wait.value_from.find(grp);
		return (v != c.wait.value_from.end() && v->second == m.h.src) ||
		       std::any_of(c.wait.from.begin(), c.wait.from.end(), [&](const auto &f) { return f.second.node == m.h.src && in_group(f.first) == grp; });
	};
	if (auto p = c.wait.pulled_at.find(m.h.src); p != c.wait.pulled_at.end() && asked_it()) {
		c.wait.answered_in[m.h.src] = now - std::min(now, p->second);
		c.wait.pulled_at.erase(p);
		if (auto a = c.wait.asked.find(m.h.src); a != c.wait.asked.end())
			a->second.unanswered = 0;
	}
	// how far the sender is in that step: those all-reduces' values are made
	if (n.kind != V_HIDDEN && !(m.h.flags & IN_TURN) && m.h.aux > 0 && n.step >= c.heard.told_step) {
		c.heard.told_allreduces = n.step > c.heard.told_step ? m.h.aux : std::max(c.heard.told_allreduces, m.h.aux);
		c.heard.told_step = n.step;
	}
	if (via < 0)
		made_by_in(c, m.h.src, n, m);
	if (!takes(c, n, m)) {
		counts.pieces_not_taken += m.h.part != 0;
		return;
	}
	if (!piece_in(c, n, m))
		return;
	if (n.kind == V_SUM)		// the sum stands for the partial sums (a slice of it, for that slice of them)
		for (int32_t q : ar_shards(g, n.allreduce))
			if (q != shard) {
				c.kept.vals.erase(Name{ V_PARTIAL, n.allreduce, q, n.step, n.slice });
				c.kept.coming.erase(Name{ V_PARTIAL, n.allreduce, q, n.step, n.slice });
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
	head_next(c);
	advance(c);
}

// A piece of value n, or of a checkpoint or a whole state (m.h.part; a whole one: true at once): put together with
// those that came; true once it is whole, m then holding the whole. The pieces it now knows lost are pulled at once.
// A checkpoint's or a state's pieces are of one node's copy: of another's they are not taken (checkpoints.cpp); they
// come at this node's pace, the rest asked a window at a time as they come (D3, bulk_asks).
bool NodeProtocol::piece_in(RequestState &c, const Name &n, Msg &m)
{
	if (!m.h.part) {
		c.kept.coming.erase(n);
		return true;
	}
	const bool bulk = n.kind == V_CHECKPOINT || n.kind == V_STATE;
	auto [k, fresh] = c.kept.coming.try_emplace(n);
	if (bulk && !k->second.from.empty() && !k->second.from.count(m.h.src)) {
		counts.pieces_wrong++;
		return false;
	}
	if (bulk && !k->second.asked.rounds)	// its first: the burst its giver sends unasked
		k->second.burst((int)(m.h.part >> 16), link.burst_pieces(), now);
	if (bulk)	// the rest is asked the way it comes
		k->second.asked.via = via;
	auto bulk_came = [&] {	// D3: those asked before it and not come are lost; a trip timed; the rest asked
		if (const uint64_t trip = k->second.came((int)(m.h.part & 0xffff), now))
			down.timed(m.h.src, trip);
		bulk_asks();
	};
	const int passed = k->second.passed();
	// pieces it now knows lost, or its parity come with pieces lost (they waited for it): pulled at once
	auto newly_lost = [&] {
		if ((m.h.part & 0xffff) == PARITY && k->second.lost())
			return true;
		for (int i = std::max(passed, 0), p = k->second.passed(); i < p; i++)
			if (k->second.got[i].empty())
				return true;
		return false;
	};
	switch (k->second.add(now, m.h.src, m, (size_t)link.datagram_max)) {
	case Coming::WRONG:
		counts.pieces_wrong++;
		if (fresh)
			c.kept.coming.erase(k);
		return false;
	case Coming::AGAIN:
		counts.pieces_again++;
		on_its_way(k->second, n, m);
		if (!bulk && newly_lost())
			pull_pieces(c);
		return false;
	case Coming::NEW:
		counts.pieces_taken++;
		on_its_way(k->second, n, m);
		if (bulk)
			bulk_came();
		else if (newly_lost())
			pull_pieces(c);
		return false;
	case Coming::WHOLE:
		counts.pieces_taken++;
		break;
	}
	m.data = k->second.whole();
	m.h.part = 0;
	c.kept.coming.erase(k);
	counts.pieces_whole++;
	if (bulk)	// its window is free for the others
		bulk_asks();
	return true;
}

// Does this node take the value (or a piece of it) now: it holds the state, does not have it, and it is of a
// step to come, not one done (nor, within the step being computed, of an all-reduce that has its sum, or whose partial
// sums the compute side is adding: given away, they are not in kept.vals, and a piece of one that came late, the copy
// of its last piece say, would begin it anew, every other piece taken for lost and pulled again).
bool NodeProtocol::takes(const RequestState &c, const Name &n, const Msg &m) const
{
	if (head_input(n))
		return !c.kept.vals.count(n) && takes_head_input(c, n.step);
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
	if (n.kind != V_PARTIAL && (n.kind != V_SUM || !n.slice))	// a sum whole comes only when pulled
		return true;
	if (n.kind == V_PARTIAL && c.kept.vals.count(Name{ V_SUM, n.allreduce, g, n.step, n.slice }))
		return false;
	if (n.kind == V_PARTIAL && c.computing.on && n.step == c.computing.step && (int)n.allreduce == c.computing.adding)
		return false;
	// A partial sum (a slice of one, of the sum) that came before its all-reduce is kept only while there is room:
	// the next all-reduce's always; of the all-reduces beyond, Settings::ahead_kb in all, those coming in pieces at
	// their whole size, a value let in for its first piece. What is not kept is pulled by name when its
	// all-reduce comes.
	if ((n.step == next && n.allreduce == allreduces_done) || c.kept.coming.count(n))
		return true;
	auto ahead = [&](const Name &o, bool mine) {	// a slice of a sum this node used is its own
		return ((o.kind == V_PARTIAL && o.at != shard) || (o.kind == V_SUM && o.slice && !mine)) &&
		       (o.step != next || o.allreduce != allreduces_done);
	};
	size_t bytes = m.h.part ? (size_t)(m.h.part >> 16) * (size_t)link.datagram_max : m.data.size();
	for (const auto &[o, v] : c.kept.vals)
		if (ahead(o, v.mine))
			bytes += v.data.size();
	for (const auto &[o, k2] : c.kept.coming)
		if (ahead(o, false))
			bytes += k2.got.size() * (size_t)link.datagram_max;
	return bytes <= (size_t)set.ahead_kb * 1024;
}

// The head's input of step i, on a node of a stage before the last: taken while its rows of it are to be computed, of no
// state: the node is ready (its shard's rows are there), has not made its partial sum of the head of that step nor is
// making it, and the last stage has not done the step (it has the step's token then: nobody waits for it)
bool NodeProtocol::takes_head_input(const RequestState &c, int32_t i) const
{
	return ready && c.head.step != i && !c.kept.vals.count(Name{ V_PARTIAL, HEAD_ALLREDUCE, shard, i }) && top(c) < i;
}

// R4, pulled: the value if this node has it, whoever pulls; else its record, with the names. Pulled
// partial sums of an all-reduce whose sum it has, it gives the sum, once. A value asked about (WANT_ASK) that
// is larger than a datagram, or asked only to say about (WANT_SAY), is not given: the record says the node has it
// (NAME_HAVE), and the node that asked pulls its pieces from one node. A value on its way to the node that pulls (it
// has not left this node's link yet) is not sent again: the record says so (NAME_COMING). So of a checkpoint it has:
// it goes later (read off the loop, then behind what else this node sends: D3). A value it makes and has not made
// yet, while on its way to it: the node that asked is told when it is made (promise).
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
	// evidence, if that node waited for it since before the value should have come (late). The head's input a node of
	// another stage comes to only when its partial sum of the head is pulled from it: its pull is the evidence
	auto give_value = [&](const Want &w, const Name &vn, Value &v, bool made_here) {
		Name said = w.name;
		const bool fits = v.data.size() <= (size_t)link.datagram_max;
		const bool head_in = vn.kind == V_HIDDEN && vn.at == lay.G - 1 && lay.last_stage(shard);
		if (made_here && v.mine && (w.how == WANT_ALL || (w.how == WANT_ASK && fits)))
			late(c, src, std::max(v.born, v.out), v.data.size(), head_in ? -1 : waited, sent_there(v, src));
		if (in_flight(v, src))
			said.kind |= NAME_COMING;
		else if ((w.how == WANT_ASK && !fits) || w.how == WANT_SAY)
			said.kind |= NAME_HAVE;
		else {
			Msg a = value_msg(c, vn, v);
			counts.answered++;
			if (src >= lay.N) {		// a client's: whole, reliably
				counts.answered_bytes += a.data.size();
				answer(src, std::move(a), true);
			} else {
				// in pieces: back through the node that passed the pull on (via), each piece passed on as a
				// datagram (relay_pieces); else straight to the node that pulled, and across a one-way fault
				// (relay_due: what goes straight may not arrive) through one other node too (relay_for)
				const Want *these = w.how == WANT_THESE && vn == w.name ? &w : nullptr;
				const std::vector<Msg> ps = pieces_of(Msg(a), (size_t)link.datagram_max, these);
				const size_t pieces = ps.size();
				size_t bytes = 0;
				if (via >= 0 && set.relay)
					bytes = relay_pieces(via, src, ps);
				else {
					if (set.relay_heard && relay_due_to(src))
						if (const int r = relay_for(src); r >= 0)
							relay_pieces(r, src, ps);
					bytes = send_these(src, std::vector<Msg>(ps));
				}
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
	// until when what is said to be on its way will have left this node's link up (NAME_COMING)
	uint64_t until = up.free_at();
	for (const Want &w : wants) {
		const Name &n = w.name;
		if (n.kind == V_TOKEN) {
			auto it = c.kept.ys.find(n.step);
			if (it != c.kept.ys.end()) {
				if (it->second.mine)
					late(c, src, it->second.born, 4, waited, pushes_to(c, id, n, src));
				give(token_msg(c, n.step, it->second), false);
				continue;
			}
		} else if (n.kind == V_REQ) {
			if (c.known.has_req) {
				give(request_msg(c), true);
				continue;
			}
		} else if (n.kind == V_CHECKPOINT || n.kind == V_STATE) {
			// D3: a checkpoint it has goes later (read, then behind what else it sends): on its way, as a value
			// not yet off its link up. So the node pulling it, which may not have heard of this node (it does not
			// store the node's shard: it is not a neighbour), does not take it for gone nor that checkpoint for a dead end.
			// Pieces asked by piece (a window, or those lost): they come, nothing said; but those asked again that
			// wait here still (this node's link up is busy with what goes before them): said to be on their way, and
			// for how long, so that the taker neither takes them for lost again nor this node for gone. So of a
			// whole state it gave: what is missing of it, from its bytes while it has them (steps.cpp)
			bool waiting = false;
			if (n.kind == V_CHECKPOINT ? give_checkpoint(c, w, src, &waiting) : give_state(c, w, src, &waiting)) {
				if (w.how == WANT_THESE && !waiting)
					continue;
				nots.push_back(n);
				nots.back().kind |= NAME_COMING;
				until = std::max(until, given_until({ c.id, n, src }));
				continue;
			}
		} else {
			// a partial sum whose all-reduce's sum this node has: wanted by piece, its pieces (the node that
			// pulls has the rest of it), when this node has it still (its own: summed); wanted whole or asked
			// about, the sum, once for all of the all-reduce's partial sums wanted
			const bool partial = n.kind == V_PARTIAL && n.at >= 0 && n.at < lay.S;
			const Name s{ V_SUM, n.allreduce, partial ? sum_stage(n) : 0, n.step, n.slice };
			const bool by_sum = partial && (w.how != WANT_THESE || !c.kept.vals.count(n)) && c.kept.vals.count(s);
			auto it = c.kept.vals.find(n);
			if (it != c.kept.vals.end() && !by_sum) {	// a slice of the sum: made here, this node's rank's
				give_value(w, n, it->second, n.kind != V_SUM || !n.slice || n.slice == lay.rank(shard) + 1);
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
		else if (w.how != WANT_THESE)	// on its way to it: tells the node when it has made it
			promise(c, n, src, w.how == WANT_ASK);
	}
	if (nots.empty() || src >= lay.N)
		return;
	counts.said_no += !nots.empty();
	counter++;
	Msg a = msg(K_RECORD, c.id, c.attempt);
	a.h.flags = REC_NO;
	a.h.aux = (int32_t)std::min<uint64_t>((until > now ? until - now : 0) / 1000000 + 1, INT32_MAX);	// NAME_COMING: how long
	a.data = pack_record(record(false), nots);
	answer(src, std::move(a), false);
}

// the values this request waits for now
std::vector<Name> NodeProtocol::wanted(const RequestState &c) const
{
	std::vector<Name> out;
	if (fetching(c))	// C6: the checkpoint it takes
		out.push_back(Name{ V_CHECKPOINT, 0, shard, best_source(c).step });
	if (!ready)
		return out;
	// before the last stage: the head's input of a step whose partial sum of the head this node promised (a node of
	// its stage's partner pulled it from this one), not made nor being made, the last stage not past it. Of no state
	if (shard >= 0 && !lay.last_stage(shard))
		for (const auto &[n, by] : c.kept.promised)
			if (head_partial(n) && n.at == shard && n.step > top(c) && c.head.step != n.step && !c.kept.vals.count(n) &&
			    !c.kept.vals.count(Name{ V_HIDDEN, 0, lay.G - 1, n.step }))
				out.push_back(Name{ V_HIDDEN, 0, lay.G - 1, n.step });
	if (!c.state.held)
		return out;
	const int g = lay.stage(shard), k = lay.rank(shard);
	if (c.computing.on) {
		const int j = c.computing.allreduce;
		const int32_t s = c.computing.step;
		if (j < 0)
			return out;
		if (!c.computing.sliced) {
			if (c.computing.adding != j && !c.kept.vals.count(Name{ V_SUM, (uint8_t)j, g, s })) {
				// a partner's partial sum of the head is made of the shards' whose partner it is (try_sum)
				if (!c.computing.head_rows.empty() && !c.kept.vals.count(Name{ V_PARTIAL, (uint8_t)j, shard, s }))
					for (int32_t q : lay.head_served(shard))
						if (!c.kept.vals.count(Name{ V_PARTIAL, (uint8_t)j, q, s }))
							out.push_back(Name{ V_PARTIAL, (uint8_t)j, q, s });
				for (int32_t q : ar_shards(g, (uint32_t)j)) {
					const Name n{ V_PARTIAL, (uint8_t)j, q, s };
					if (q != shard && !c.kept.vals.count(n))
						out.push_back(n);
				}
				// the head's: or the step's token, which stands for its sum (try_sum). A node of the last stage that
				// has it runs the step without the head and makes no partial sum of it (advance): those that
				// lack it take it from such a node, or from a client
				if (j == HEAD_ALLREDUCE && token_of(c, s) == NO_TOKEN)
					out.push_back(Name{ V_TOKEN, 0, 0, s });
			}
			return out;
		}
		// in slices: this node's rank's slice of the other shards' partial sums, unless it has that slice of the
		// sum or is adding them; then the other slices of the sum (after the checkpoint it takes, if any: what it
		// waits for of its step is said whether it takes one or not)
		const size_t before = out.size();
		if (c.computing.adding != j && !c.kept.vals.count(Name{ V_SUM, (uint8_t)j, g, s, (uint8_t)(k + 1) }))
			for (int kk = 0; kk < lay.P; kk++) {
				const Name n{ V_PARTIAL, (uint8_t)j, lay.shard(g, kk), s, (uint8_t)(k + 1) };
				if (kk != k && !c.kept.vals.count(n))
					out.push_back(n);
			}
		if (out.size() > before)
			return out;
		for (int r = 0; r < lay.P; r++) {
			const Name n{ V_SUM, (uint8_t)j, g, s, (uint8_t)(r + 1) };
			if (r != k && !c.kept.vals.count(n))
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
	case V_SUM:		// a slice of the sum: the nodes of the shard of its rank
		return n.slice >= 1 && n.slice <= lay.P && n.at >= 0 && n.at < lay.G && shard_ == lay.shard(n.at, n.slice - 1);
	case V_HIDDEN:
		return lay.stage(shard_) == n.at;
	case V_TOKEN:
		return lay.last_stage(shard_);
	default:
		return false;
	}
}

// The shard whose nodes make value n and push it to this node: a partial sum's, a slice of the sum's rank's, the
// shard of this node's rank of the stage that hands it on. -1: none (a token, a sum whole)
int32_t NodeProtocol::sent_from(const Name &n) const
{
	switch (n.kind) {
	case V_PARTIAL:
		return n.at;
	case V_SUM:
		return n.slice >= 1 && n.slice <= lay.P && n.at >= 0 && n.at < lay.G ? lay.shard(n.at, n.slice - 1) : -1;
	case V_HIDDEN:		// the head's input: from its stage's partner
		if (head_input(n))
			return lay.head_from(lay.stage(shard));
		return n.at >= 0 && n.at < lay.G ? lay.shard(n.at, lay.rank(shard)) : -1;
	default:
		return -1;
	}
}

// The shards whose partial sums all-reduce j of stage g adds, in the order they are added: the stage's, by rank (the
// head's: the last stage's, each with the best of the shards whose partner it is)
std::vector<int32_t> NodeProtocol::ar_shards(int g, uint32_t allreduce) const
{
	std::vector<int32_t> out;
	for (int kk = 0; kk < lay.P; kk++)
		out.push_back(lay.shard(allreduce == HEAD_ALLREDUCE ? lay.G - 1 : g, kk));
	return out;
}

// Whom to pull a value from. First: the nodes that make it on the shard it comes to this node from (sent_from; the
// head's input, its stage's partner), the nodes of this node's own shard, a token's clients. Wide: every node of the
// stage that makes it and of the stage that takes it (of the head's partial sum of a shard of another stage, the
// nodes of that shard; of its input, every node of the last stage: they make the same bits).
std::vector<int> NodeProtocol::targets(const RequestState &c, const Name &n, bool wide) const
{
	const int g = lay.stage(shard), k = lay.rank(shard);
	if (n.kind == V_CHECKPOINT)	// D2: the holders, first or wide
		return checkpoint_holders(c, n);
	std::vector<int> out = wide ? directory.stage_holders(g) : directory.holders(shard);
	auto add = [&](const std::vector<int> &v) { out.insert(out.end(), v.begin(), v.end()); };
	switch (n.kind) {
	case V_PARTIAL:
	case V_SUM:
		if ((!wide || head_partial(n)) && sent_from(n) >= 0)
			add(directory.holders(sent_from(n)));
		break;
	case V_HIDDEN:
		if (wide)
			add(directory.stage_holders(n.at));
		else if (sent_from(n) >= 0)
			add(directory.holders(sent_from(n)));
		break;
	case V_TOKEN:
		add(wide ? directory.stage_holders(lay.G - 1) : directory.holders(lay.shard(lay.G - 1, k)));
		[[fallthrough]];
	case V_REQ:
		for (const auto &[cl, t] : c.clients.heard)
			if (now - t <= ms_ns(set.gone_ms))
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
	if (!c.state.held || !makes(shard, n) || (head_partial(n) && !lay.last_stage(shard)))	// the head's: made again of its
		return false;										// input, of no state
	if (c.state.done >= n.step)
		return true;
	return (n.kind == V_PARTIAL || n.kind == V_SUM) && c.computing.on && c.computing.step == n.step &&
	       c.computing.allreduces_done > n.allreduce;
}

// A value is at a dead end: of the nodes that make it and can be pulled from, those with a
// usable state are all beyond it (at least one), and every other node that can be has
// answered too, none with the value. Then nobody has it and nobody will compute it again.
// A token is never at one: a node of the last stage whose state is beyond a step has its token
// (the step gave it; a state taken whole comes with the tokens). Nor is the head's input on a node of another stage,
// nor the head's partial sum: of a shard of another stage, of no state, any node of the shard makes it again of the
// input, which the last stage keeps (a node not there for it is one for the shard's step after too); of a shard of the
// last stage, a node of it beyond the step has the step's token, which stands for the head's sum (try_sum), and the
// node waiting for them pulls it too (wanted).
bool NodeProtocol::dead_end(const RequestState &c, const Name &n) const
{
	if (n.kind == V_CHECKPOINT)	// every holder that is there has said it has not (checkpoints.cpp)
		return checkpoint_dead_end(c, n);
	if (head_input(n) || head_partial(n))
		return false;
	auto it = c.wait.no.find(n);
	if (n.kind != V_PARTIAL && n.kind != V_HIDDEN && n.kind != V_SUM)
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
// pusher did not know of yet: each all-reduce before is waited for otherwise); so is each slice of its sum. A
// slice of shard q's partial sum whose all-reduce's slice of the sum that q's nodes make is here (or coming): they had
// it. And this stage's input of a step whose all-reduce a node of this stage told of: that node had it. And a value
// that a node making it has passed (made_by): it made it before what came from it. The head's input of a step whose
// partial sum of the head a node asked this one for: the node that asked made it (it is of the stage's partner, in
// its head's all-reduce).
bool NodeProtocol::made(const RequestState &c, const Name &n) const
{
	if (head_input(n))
		for (const auto &[p, by] : c.kept.promised)
			if (head_partial(p) && p.step == n.step)
				return true;
	if ((n.kind == V_PARTIAL || n.kind == V_SUM) && n.step == c.heard.told_step && n.allreduce < c.heard.told_allreduces)
		return true;
	for (const auto &[x, o] : c.heard.made_by)
		if (passed(c, n, x))
			return true;
	if (n.kind == V_PARTIAL && n.slice && n.at >= 0 && n.at < lay.S) {
		const Name s{ V_SUM, n.allreduce, lay.stage(n.at), n.step, (uint8_t)(lay.rank(n.at) + 1) };
		if (c.kept.vals.count(s) || c.kept.coming.count(s))
			return true;
	}
	// a node of this stage told of an all-reduce of step s: it had the stage's input of step s (at stage 0, the
	// token of step s - 1)
	const int32_t g0 = shard >= 0 ? lay.stage(shard) : -1;
	if ((n.kind == V_TOKEN && g0 == 0 && n.step < c.heard.told_step) ||
	    (n.kind == V_HIDDEN && g0 > 0 && n.at == g0 - 1 && n.step <= c.heard.told_step))
		return true;
	int g;
	if (n.kind == V_PARTIAL)
		g = sum_stage(n);
	else if (n.kind == V_SUM)
		g = n.at;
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

// The order in which a node makes a request's values: by step; in a step by all-reduce, its partial sum (or its
// slices) before the slice of the sum its shard makes; what its stage hands on after the step's all-reduces, and on
// a stage before the last its partial sum of the head after that (made of the last stage's input, after the step);
// the last stage's input to the head before its partial sum of the head, after its other all-reduces. -1: a value
// not pushed when made (a token goes by its own way; a sum whole only when pulled; a checkpoint)
int64_t NodeProtocol::making_order(const Name &n) const
{
	const int64_t s = (int64_t)n.step << 10;
	switch (n.kind) {
	case V_PARTIAL:
		if (head_partial(n) && n.at >= 0 && n.at < lay.S && !lay.last_stage(n.at))
			return s | 1023;
		return s | ((int64_t)n.allreduce << 1);
	case V_SUM:
		return n.slice ? s | ((int64_t)n.allreduce << 1) | 1 : -1;
	case V_HIDDEN:
		return s | (n.at == lay.G - 1 ? (HEAD_ALLREDUCE << 1) - 1 : 1022);
	default:
		return -1;
	}
}

// Value n of node x's making came from x straight (not passed on by another node: another path, in no order with
// x's own datagrams), with x's progress in its step (its all-reduces done, those of a partial sum or a slice of the
// sum not sent in turn): x has made every value before it in the making order, and pushed them when it made them.
// One node's datagrams to another keep their order on the way, so what of those x pushed to this node has come or
// is lost (sender_passed): it is pulled now, the link quiet or not. An answer leaves when the pull comes, not when the
// value is made: of that, this says nothing.
void NodeProtocol::made_by_in(RequestState &c, int x, const Name &n, const Msg &m)
{
	if (x < 0 || x >= lay.N || !makes(directory[x].shard, n))
		return;
	int64_t o = making_order(n);
	if (o < 0)
		return;
	if (n.kind != V_HIDDEN && !(m.h.flags & IN_TURN) && m.h.aux > 0)
		o = std::max(o, ((int64_t)n.step << 10) | ((int64_t)m.h.aux << 1));
	auto [it, fresh] = c.heard.made_by.try_emplace(x, o);
	if (!fresh && o <= it->second)
		return;
	const int64_t before = fresh ? -1 : it->second;
	it->second = o;
	auto now_passed = [&](const Name &t) {
		const int64_t k = making_order(t);
		return k >= before && k < o && sender_passed(c, t) >= 0;
	};
	bool any = false;
	for (const Name &b : c.wait.block)
		any = any || now_passed(pulled_as(c, b));
	for (const auto &[t, k] : c.kept.coming)
		any = any || now_passed(t);
	if (any)
		pull_pieces(c);
}

// node x makes value n and has made it: something it made after n came from it (made_by)
bool NodeProtocol::passed(const RequestState &c, const Name &n, int x) const
{
	auto it = c.heard.made_by.find(x);
	const int64_t o = making_order(n);
	return it != c.heard.made_by.end() && o >= 0 && o < it->second && makes(directory[x].shard, n);
}

// What is missing of value t (a value waited for as pulled: pulled_as) is lost, by what came after it from the
// nodes that send it to this node: every node pieces of it came from, and every node that pushes it by the records
// (a slice: two, pushers_of; a copy from one may still come when the other's is lost), made it and has passed it,
// none being the node it was last pulled from (its answer leaves when the pull comes), and one of them is known to
// have. That node (which has it), or -1. Passed: something it made after t came from it (made_by), or it said
// straight that it has t, none of it on its way from it (said_has): it says so only once its push of t here has left
// its link up, and its datagrams to this node keep their order, so what came of t came before its answer.
int NodeProtocol::sender_passed(const RequestState &c, const Name &t) const
{
	auto f = c.wait.from.find(t);
	const int pulled = f != c.wait.from.end() ? f->second.node : -1;
	auto said = c.wait.said_has.find(t);
	auto sent_all = [&](int x) {
		return x != pulled && (passed(c, t, x) || (said != c.wait.said_has.end() && said->second.count(x)));
	};
	int by = -1;
	if (auto k = c.kept.coming.find(t); k != c.kept.coming.end()) {
		if (k->second.from.empty())
			return -1;
		for (const auto &[x, h] : k->second.from)
			if (!sent_all(x))
				return -1;
		by = k->second.from.begin()->first;
	}
	if (const int32_t q = sent_from(t); q >= 0)
		for (int x : directory.holders(q))
			if (pusher_of(c, x, t)) {
				if (!sent_all(x))
					return -1;
				if (by < 0)
					by = x;
			}
	return by;
}

// What it waits for, looked at whenever that may have changed: the wait counts from when it began. Values known
// to be made of which nothing came are asked about as soon as nothing more comes on the link (pull): waiting
// for their pushes is waiting for nothing.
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
	if (!c.wait.block.empty() && !c.wait.asked_made && all_made(c))
		pull(c);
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
	return ms_ns(n.kind == V_PARTIAL || n.kind == V_SUM ? set.quiet_ms : set.wait_in_ms);
}

// The values of one all-reduce (its partial sums and its sum) go together on the link; any other value goes alone
Name NodeProtocol::in_group(const Name &n) const
{
	if (n.kind == V_PARTIAL && n.at >= 0 && n.at < lay.S)
		return Name{ V_SUM, n.allreduce, sum_stage(n), n.step };
	return n;
}

// Something of a value waited for, or of the all-reduce one is of, came within quiet_ms: what is behind it on
// the link down may be the value of which nothing came yet
bool NodeProtocol::still_coming(const RequestState &c) const
{
	for (const Name &n : c.wait.block)
		if (auto it = c.wait.last_in.find(in_group(n)); it != c.wait.last_in.end() && !reached(it->second + ms_ns(set.quiet_ms)))
			return true;
	return false;
}

// how long node x's last answer to a pull from this node took (0: none came yet)
uint64_t NodeProtocol::answer_time(const RequestState &c, int x) const
{
	auto it = c.wait.answered_in.find(x);
	return it != c.wait.answered_in.end() ? it->second : 0;
}

// Node x was pulled from and its answer has not come in the time it takes: quiet_ms and as long as its last answer
// took, twice that for each pull in a row it did not answer (it may be gone, or not know the request), a poll
// period at most
bool NodeProtocol::overdue(const RequestState &c, int x) const
{
	auto p = c.wait.pulled_at.find(x);
	if (p == c.wait.pulled_at.end())
		return false;
	auto a = c.wait.asked.find(x);
	const int k = std::min(a != c.wait.asked.end() ? a->second.unanswered : 0, 6);
	return reached(p->second + std::min<uint64_t>(ms_ns(set.poll_ms), (ms_ns(set.quiet_ms) + answer_time(c, x)) << k));
}

// Node x is silent: two of its answers in a row are missing (asked again and that answer overdue too, or asked once
// more since without one). One answer missing is as likely a datagram lost as a node gone or cut off; two in a row, a
// node that does not answer. Not only while the last is overdue: a node is asked again as soon as it is (ask_due), and
// the nodes asked first would be silent together only when their answers fell due in one tick
bool NodeProtocol::silent(const RequestState &c, int x) const
{
	auto a = c.wait.asked.find(x);
	return a != c.wait.asked.end() && (a->second.unanswered >= 2 || (a->second.unanswered == 1 && overdue(c, x)));
}

// node x pushes value n to this node, by the records (it is on the shard that makes it, and pushes it here: pushes_to)
bool NodeProtocol::pusher_of(const RequestState &c, int x, const Name &n) const
{
	return x >= 0 && x < lay.N && directory[x].shard >= 0 && makes(directory[x].shard, n) && pushes_to(c, x, n, id);
}

// Node x is asked now, by its answers: one never asked in this wait, at once; one asked, once its answer is
// overdue; one that answered, at once if it was asked before what is waited for came to be known made, else a poll
// period after it (a maker on its way tells when it has made the value: promise)
bool NodeProtocol::ask_due(const RequestState &c, int x) const
{
	if (c.wait.pulled_at.count(x))
		return overdue(c, x);
	auto a = c.wait.asked.find(x);
	if (a == c.wait.asked.end() || !a->second.answered || a->second.again)
		return true;
	return reached(a->second.answered + ms_ns(set.poll_ms));
}

// Value grp (an all-reduce's partial sums: their in_group) was asked for from a node (WANT_ASK) that has not answered
// and is not overdue, and that answered the question before (one that missed it is no evidence of an answer
// coming): what it gives is waited for
bool NodeProtocol::asked_for(const RequestState &c, const Name &grp) const
{
	auto v = c.wait.value_from.find(grp);
	if (v == c.wait.value_from.end() || !c.wait.pulled_at.count(v->second) || overdue(c, v->second))
		return false;
	auto a = c.wait.asked.find(v->second);
	return a == c.wait.asked.end() || a->second.unanswered == 0;
}

// The values waited for of which nothing came, and that no node said it has: asked about (WANT_ASK), from the
// nodes asked first that can have them, or from everyone (wide). So is a value partly in that every node that can have
// it was pulled from by piece, none of it coming (pull_pieces' round): their answers, not the pulls, show whether it
// is at a dead end (tick_request), as of a value of which nothing came. A value that fits a datagram comes in answer; of a
// larger one the answers say who has it, and its pieces are pulled from one (pull_pieces). Asked when nothing of
// what this node waits for, nor of the all-reduce it waits in, has come for quiet_ms (still_coming), once known to
// be made or after its wait (wait_of); each node by its answers (ask_due); those asked before everything waited
// for came to be known made, again as soon as they have answered. A value a node said it has is not asked about: its
// pieces are pulled (pull_pieces). Of the nodes asked about a value, one is asked for it (WANT_ASK), the others only
// to say (WANT_SAY).
void NodeProtocol::pull(RequestState &c)
{
	if (c.wait.block.empty() || still_coming(c))
		return;
	if (!c.wait.asked_made && all_made(c)) {
		c.wait.asked_made = true;
		counts.pulls_at_once++;
		for (auto &[x, a] : c.wait.asked)
			a.again = true;
	}
	std::map<int, std::vector<Want>> by;
	std::map<Name, std::vector<int>> due;	// a value's nodes due (an all-reduce's partial sums as one: in_group)
	for (const Name &n : c.wait.block) {
		const auto f = c.wait.from.find(pulled_as(c, n));
		const bool round = f != c.wait.from.end() && f->second.round;	// pulled by piece from everyone: no piece came
		if (c.kept.coming.count(pulled_as(c, n)) && !round)
			continue;
		if (auto cu = c.wait.coming_until.find(n); cu != c.wait.coming_until.end() && !reached(cu->second))
			continue;
		if (!made(c, n) && !reached(c.wait.t_block + wait_of(n)))
			continue;
		if (!round && sender_passed(c, n) >= 0)
			continue;	// lost by what came after it from its pusher: pull_pieces pulls it
		auto no = c.wait.no.find(n);
		const bool said = no != c.wait.no.end() && std::any_of(no->second.begin(), no->second.end(), [](const auto &a) { return a.second == HAS; });
		if (said)
			continue;	// pull_pieces pulls it
		const bool value = n.kind == V_HIDDEN || n.kind == V_PARTIAL || n.kind == V_SUM;
		Want w;
		w.name = n;
		for (int x : n.kind == V_CHECKPOINT ? checkpoint_asked(c, n) : targets(c, n, c.wait.wide || n.kind == V_REQ))
			if (ask_due(c, x)) {
				by[x].push_back(w);
				if (value)
					due[in_group(n)].push_back(x);
			}
	}
	// A value is asked for from one node (WANT_ASK; it gives it if it fits a datagram), the first of ask_order of
	// those due that answered their question before (else of all those due), unless the node last asked for it is
	// waited for (asked_for); the others only say (WANT_SAY): so one node gives it, not each one asked. Those that
	// have it by evidence first.
	for (auto &[grp, xs] : due) {
		auto has = [&](int x) {
			int h = 0;
			for (const Name &n : c.wait.block)
				if (in_group(n) == grp) {
					if (auto no = c.wait.no.find(n); no != c.wait.no.end())
						if (auto a = no->second.find(x); a != no->second.end() && (a->second == HAS || a->second == COMING))
							h = 2;
					if (has_by_evidence(c, n, x))
						h = std::max(h, 1);
				}
			return h;
		};
		int one = -1;
		if (!asked_for(c, grp)) {
			std::sort(xs.begin(), xs.end());
			xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
			std::vector<int> answering;	// due now, not because their answer is overdue
			for (int x : xs)
				if (!c.wait.pulled_at.count(x))
					answering.push_back(x);
			one = ask_order(answering.empty() ? std::move(xs) : std::move(answering), name_key(grp), has,
					[&](int x) { return pushes_here(c, x, grp.kind == V_HIDDEN); }).front();
			c.wait.value_from[grp] = one;
		}
		for (auto &[x, wants] : by)
			for (Want &w : wants)
				if (in_group(w.name) == grp && x != one)
					w.how = WANT_SAY;
	}
	const uint64_t waited = (now - c.wait.t_block) / 1000000;
	for (auto &[x, wants] : by) {
		for (const Want &w : wants) {
			counts.pulled_partials += w.name.kind == V_PARTIAL || w.name.kind == V_SUM;
			counts.pulled_inputs += w.name.kind == V_HIDDEN;
			counts.pulled_tokens += w.name.kind == V_TOKEN;
			counts.asked++;
			counts.asked_say += w.how == WANT_SAY;
		}
		counts.pulls++;
		Msg m = msg(K_PULL, c.id, c.attempt);
		m.h.aux = (int32_t)std::min<uint64_t>(waited, INT32_MAX - 1) + 1;
		m.data = pack_wants(wants);
		RequestState::Wait::Asked &a = c.wait.asked[x];
		a.unanswered = c.wait.pulled_at.count(x) ? a.unanswered + 1 : 0;
		a.again = false;
		c.wait.pulled_at[x] = now;
		ask_to(x, std::move(m));
	}
	if (c.wait.wide && !c.wait.t_wide && !by.empty())
		c.wait.t_wide = now;
}

// The values waited for of which pieces came, or that a node said it has, and the values coming in pieces that
// are not waited for yet (what the stage before hands on comes while this node computes the step before: a piece
// of it lost is pulled now, not once this node comes to wait for it, a round trip later): what is missing of each
// is pulled from one node, the first of ask_order; at once the pieces known lost (Coming::lost), the others once the link
// has been quiet for Settings::quiet_ms (and, of a value whose first piece said when the rest would have left its
// sender, after that). Pieces came of it from that node since, the rest from it again; none came, from the next
// (a value pulled whole: from the same node once more first), and a node that gave none is asked again only once
// every node that can have it was. A checkpoint or a whole state coming in pieces is asked at this node's pace
// instead (checkpoints.cpp, bulk_tick).
void NodeProtocol::pull_pieces(RequestState &c)
{
	const uint64_t q = ms_ns(set.quiet_ms);
	const uint64_t waited = (now - c.wait.t_block) / 1000000;
	std::set<Name> pulled;
	std::map<int, std::vector<Want>> by;	// one pull to each node
	std::vector<Name> names = c.wait.block;
	for (const auto &[t, k] : c.kept.coming)
		names.push_back(t);
	for (const Name &n : names) {
		if (n.kind != V_PARTIAL && n.kind != V_HIDDEN && n.kind != V_SUM && n.kind != V_CHECKPOINT && n.kind != V_STATE)
			continue;
		const Name t = pulled_as(c, n);
		if (!pulled.insert(t).second)
			continue;
		if (auto cu = c.wait.coming_until.find(n); cu != c.wait.coming_until.end() && !reached(cu->second))
			continue;	// on its way from a node, by what it said: waited for
		if (n.kind == V_CHECKPOINT || n.kind == V_STATE)	// at this node's pace (checkpoints.cpp, bulk_tick)
			continue;
		auto k = c.kept.coming.find(t);
		auto no = c.wait.no.find(n);
		const int shown = sender_passed(c, t);	// lost by what came after it from the nodes that send it
		auto has = [&](int x) {
			if ((k != c.kept.coming.end() && k->second.from.count(x)) || x == shown)
				return 2;
			if (no != c.wait.no.end()) {
				auto a = no->second.find(x);
				if (a != no->second.end() && (a->second == HAS || a->second == COMING))
					return 2;
			}
			return has_by_evidence(c, n, x) ? 1 : 0;
		};
		bool said = shown >= 0;
		if (no != c.wait.no.end())
			for (const auto &[x, a] : no->second)
				said = said || a == HAS;
		if (k == c.kept.coming.end() && !said)
			continue;
		// nothing of it came, a node has it, and the node it was asked for from has not answered yet (it gives it if
		// it fits a datagram): waited for. Not so for its pusher's "not yet": that shows the value is not lost, not
		// that it comes soon, and a pusher slower than the node that has it would set the stage's pace
		if (k == c.kept.coming.end() && asked_for(c, in_group(n)))
			continue;
		// the rest of it said to be on its way from its sender (send_in_turn): only what is known lost; all that is
		// missing once its senders have passed it
		const bool quiet_rest = reached(down.quiet_at()) && (k == c.kept.coming.end() || reached(k->second.until + q));
		const bool rest = quiet_rest || shown >= 0;
		if (!rest && (k == c.kept.coming.end() || !k->second.lost()))
			continue;
		// lost by what came after it of the value alone, its parity still to come (from the one node its pieces came
		// from, not in answer to a pull: with_parity): that puts one piece together, and comes after the last; what is
		// still lost once it came is pulled then. Waited for while it can be on its way: until quiet_ms after a piece
		// of the value last came, or after the time its sender said all of it would have left its link up (in turn)
		if (!rest && k->second.parity.empty() && k->second.from.size() == 1 &&
		    !reached(std::max(k->second.last, k->second.until) + q)) {
			const int x = k->second.from.begin()->first;
			const auto pf = c.wait.from.find(t);
			if ((pf == c.wait.from.end() || pf->second.node != x) && with_parity(c, t, x, id))
				continue;
		}
		const int missing = k == c.kept.coming.end() ? INT32_MAX : k->second.missing;
		RequestState::Wait::From &f = c.wait.from[t];
		bool same = false;	// from the node pulled from once more
		if (f.node >= 0) {
			// pulled lately: its pieces may not have begun to come. They begin when what that node sends before
			// them has gone, which this node cannot see: it waits quiet_ms, and as long as that node's last
			// answer to a pull from this node took (what it sent before then).
			if (!reached(f.t + q + answer_time(c, f.node)))
				continue;
			// None came from it. Of a value nothing of which had come (pulled whole), the pull may have been
			// lost: from that node once more, which costs a datagram, not a copy (a node whose answer is still
			// on its link up says that it is coming, and does not send it again). None after that either, in
			// as long again: the node is gone, or busier than its last answer showed, and from the next. Of a
			// value of which pieces came, from the next at once: it is pulled only the pieces missing.
			if (missing >= f.missing) {
				same = missing == INT32_MAX && !f.again;
				if (!same)
					f.tried.insert(f.node);
			} else {	// pieces came of it since, from that node too: the rest from it, not from another
				same = k != c.kept.coming.end() && k->second.from.count(f.node);
				f.round = false;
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
		if (shown >= 0)
			can.push_back(shown);
		for (int x : targets(c, n, true))
			can.push_back(x);
		std::sort(can.begin(), can.end());
		can.erase(std::unique(can.begin(), can.end()), can.end());
		std::erase_if(can, [&](int x) { return x == id || x >= lay.N || f.tried.count(x) || (!has(x) && !makes(directory[x].shard, n)); });
		if (can.empty()) {	// every one asked: from the first again, and asked about as of everyone (pull)
			f.tried.clear();
			f.node = -1;
			f.again = false;
			f.round = true;
			continue;
		}
		const std::vector<int> order = ask_order(std::move(can), name_key(t), has, [&](int x) { return pushes_here(c, x, n.kind == V_HIDDEN); });
		Want w;
		if (k != c.kept.coming.end())
			w = k->second.want(t, !rest);
		else {
			w.name = n;
			w.how = WANT_ALL;
			if (n.kind == V_HIDDEN)		// none of its push came: its input pulled whole (a node catching
							// up is not caught up by that step: catching_up)
				c.lag.pulled = std::max(c.lag.pulled, n.step);
		}
		same = same && std::find(order.begin(), order.end(), f.node) != order.end();
		f.again = same && missing == INT32_MAX;
		if (!same)
			f.node = order[0];
		// partial sums (slices of them, of the sum) of one all-reduce pulled whole: from one node, in one pull (one
		// that has their sum gives it once for all of them)
		if (!same && w.how == WANT_ALL && (n.kind == V_PARTIAL || n.kind == V_SUM))
			for (int x : order)
				if (has(x) && by.count(x) && std::any_of(by[x].begin(), by[x].end(), [&](const Want &o) {
					    return o.how == WANT_ALL && o.name.kind == n.kind && o.name.allreduce == n.allreduce &&
						   o.name.step == n.step;
				    })) {
					f.node = x;
					break;
				}
		f.t = now;
		f.missing = missing;
		counts.pulled_pieces++;
		counts.lost_by_order += shown >= 0 && !quiet_rest;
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

// what is pulled for value n waited for: a partial sum whose all-reduce's sum is coming in pieces, the sum (a slice
// of one, that slice of the sum), which stands for it, until the sum has been pulled by piece from every node that can
// have it, none of it coming (pull_pieces' round); then the partial sum itself. A node of the shard that makes a
// slice of the sum, given part of it by another node of its shard that is then gone, so makes it of its own inputs:
// waiting for the slice, it would wait for what it makes, and its "not yet" would hold the stage.
Name NodeProtocol::pulled_as(const RequestState &c, const Name &n) const
{
	if (n.kind == V_PARTIAL && n.at >= 0 && n.at < lay.S) {
		const Name s{ V_SUM, n.allreduce, sum_stage(n), n.step, n.slice };
		const auto f = c.wait.from.find(s);
		if (c.kept.coming.count(s) && (f == c.wait.from.end() || !f->second.round))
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
	if (n.kind == V_PARTIAL || n.kind == V_SUM)	// (the head's: the last stage's sum stands for it)
		return lay.stage(q) == (n.kind == V_SUM ? n.at : sum_stage(n)) && p->second.done >= n.step;
	return false;
}

// The one order in which nodes are asked for a thing, one at a time (protocol/order.h): those heard directly
// lately first, then those that have it by evidence (has: 2, it said so or sent pieces of it; 1, by its record or
// its shard), then those near (in this node's domain), then those not busy (a node that pushes what its
// shard makes: its link up carries that), then from where this node starts for the thing (thing: name_key of the
// value or the checkpoint)
std::vector<int> NodeProtocol::ask_order(std::vector<int> v, uint64_t thing, const std::function<int(int)> &has,
					 const std::function<bool(int)> &busy) const
{
	return ::ask_order(std::move(v), lay.N, order_start(id, thing), [this](int x) { return x < lay.N && directory[x].contact.both_ways(set, now); }, has,
			   [&](int x) { return lay.same_domain(id, x); }, busy);
}

// R3: what this node made stays for steps_kept steps (a prompt's chunks: chunks_kept): each all-reduce's
// sum, what its stage hands on, and its own latest partial sum (summed drops it at the next all-reduce's sum: the
// nodes it went to may still pull pieces of it after this node's step is done). What it took of a step done goes:
// the nodes that made it keep it. A checkpoint coming in pieces stays: it is of no step of this node's. The head's
// values of no state go by the last stage's steps alone (trim_heads).
void NodeProtocol::trim(RequestState &c)
{
	c.kept.trimmed = top(c);
	const int g = lay.stage(shard);
	for (auto it = c.kept.vals.begin(); it != c.kept.vals.end();) {
		const Name &n = it->first;
		const bool made = n.kind == V_SUM || (n.kind == V_HIDDEN && n.at == g) || (n.kind == V_PARTIAL && n.at == shard);
		if (!head_value(n) && (made ? n.step <= top(c) - keep_of(c, n.step, it->second.T) : n.step <= c.state.done))
			it = c.kept.vals.erase(it);
		else
			++it;
	}
	std::erase_if(c.kept.coming, [&](const auto &k) {
		return k.first.kind != V_CHECKPOINT && !head_value(k.first) && k.first.step <= c.state.done;
	});
	trim_heads(c);
}

// The head's values of no state, on a node of a stage before the last, whatever its state: the last stage's input to
// the head goes once the last stage has done its step (it has the token then), as do the promises of that step's
// partial sum of the head; this node's partial sum of the head stays as long as what it made (R3)
void NodeProtocol::trim_heads(RequestState &c)
{
	if (shard < 0 || lay.last_stage(shard))
		return;
	const int32_t top_ = top(c);
	std::erase_if(c.kept.vals, [&](const auto &kv) {
		const Name &n = kv.first;
		return head_value(n) && n.step <= (head_input(n) ? top_ : top_ - keep_of(c, n.step, kv.second.T));
	});
	std::erase_if(c.kept.coming, [&](const auto &k) { return head_input(k.first) && k.first.step <= top_; });
	std::erase_if(c.kept.promised, [&](const auto &p) { return head_value(p.first) && p.first.step <= top_; });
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
