// Values: kept (R3), pulled by name (R4), given to whoever pulls them.
//
// A node keeps what it made: each all-reduce's sum and what its stage hands on, for steps_kept steps. An
// all-reduce's partial sums are needed only for their sum, so once a node has the sum it keeps that and not the
// partial sums, and gives it to whoever pulls one of them. What a node takes (the stage before's
// output, the other shards' partial sums) it keeps until it has used it.
//
// A node that lacks a value it needs waits a while (the value is usually pushed to it), then pulls
// it by name, again and again at a fixed rate. It pulls from the nodes near it that can have it: those
// that make it on the shard it comes from, the nodes of its own shard (which take the same inputs),
// and for a token the request's clients. A node pulled from gives the value if it has it, whoever
// pulls; if not, it answers with its record. When none of the nodes near by that make the value gives
// hope (it is not there, or its record says it is beyond that step or has no usable state), the
// node pulls from everyone who can have it: the whole stage that makes it and the whole stage that takes
// it. From their records it can tell when the value is at a dead end: nobody has it and nobody will
// compute it again.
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
		m.h.aux = c.computing.allreduces_done;		// M51: how far this node is in that step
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

void NodeProtocol::value_in(RequestState &c, const Msg &m)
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
	// (F6: a token made in an attempt is to prove that each shard did the step before in that attempt).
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
	// M51: how far the sender is in that step: those all-reduces' values are made
	if (n.kind != V_HIDDEN && m.h.aux > 0 && n.step >= c.heard.told_step) {
		c.heard.told_allreduces = n.step > c.heard.told_step ? m.h.aux : std::max(c.heard.told_allreduces, m.h.aux);
		c.heard.told_step = n.step;
	}
	if (!c.state.held || c.kept.vals.count(n))
		return;
	const int k = keep_of(c, n.step, m.h.T);
	if (n.step <= c.state.done || n.step > c.state.done + k + 1)	// of a step done, nothing is taken
		return;
	if (n.kind == V_HIDDEN) {
		if (c.computing.on && n.step == c.computing.step)	// the step has its input (a second copy of it)
			return;
	} else {
		const int32_t next = c.computing.on ? c.computing.step : c.state.done + 1;
		const int allreduces_done = c.computing.on ? c.computing.allreduces_done : 0;
		if (n.step == next && n.allreduce < allreduces_done)	// that all-reduce has its sum here
			return;
		if (n.kind == V_PARTIAL) {
			if (c.kept.vals.count(Name{ V_SUM, n.allreduce, g, n.step }))
				return;
			// A partial sum that came before its all-reduce is kept only while there is room: the next
			// all-reduce's always; of the all-reduces beyond, Settings::ahead_kb in all. What is not kept
			// is pulled by name when its all-reduce comes.
			if (n.step != next || n.allreduce != allreduces_done) {
				size_t ahead = m.data.size();
				for (const auto &[o, v] : c.kept.vals)
					if (o.kind == V_PARTIAL && o.at != shard && (o.step != next || o.allreduce != allreduces_done))
						ahead += v.data.size();
				if (ahead > (size_t)set.ahead_kb * 1024)
					return;
			}
		} else	// the sum stands for the partial sums
			for (int kk = 0; kk < lay.P; kk++)
				if (lay.shard(g, kk) != shard)
					c.kept.vals.erase(Name{ V_PARTIAL, n.allreduce, lay.shard(g, kk), n.step });
	}
	Value v;
	v.data = m.data;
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

// R4, pulled: the value if this node has it, whoever pulls; else its record, with the names. Pulled
// partial sums of an all-reduce whose sum it has, it gives the sum, once.
void NodeProtocol::pull_msg(RequestState &c, const Msg &m)
{
	std::vector<Name> names, nots;
	std::set<Name> sums;
	if (!unpack_names(m.data, names))
		return;
	const int src = m.h.src;
	// a value pulled long after this node computed it and its push left (M47, L): its pushes are
	// not arriving (push.cpp)
	auto late = [&](bool mine, uint64_t born, size_t bytes) {
		if (mine && now - born > lay.ns(set.trip_ms) + (uint64_t)(bytes * 8e3 / set.trip_mbit)) {
			counts.rule_l_times += now >= c.kept.push_until && !pushes_by_record(c);	// only what rule L adds
			c.kept.push_until = now + 2 * lay.ns(set.poll_ms);
		}
	};
	auto give = [&](Msg &&a, bool reliable) {
		counts.answered++;
		counts.answered_bytes += a.data.size();
		answer(src, std::move(a), reliable);
	};
	// X13: a checkpoint it has that goes later (being read, or on its way): its record says it is there, so
	// that the node pulling it, which may not have heard of it (it does not store the node's shard: it
	// is not near), does not take it for gone and that checkpoint for a dead end
	bool coming = false;
	for (const Name &n : names) {
		if (n.kind == V_TOKEN) {
			auto it = c.kept.ys.find(n.step);
			if (it != c.kept.ys.end()) {
				late(it->second.mine, it->second.born, 4);
				give(token_msg(c, n.step, it->second), false);
				continue;
			}
		} else if (n.kind == V_REQ) {
			if (c.known.has_req) {
				give(request_msg(c), true);
				continue;
			}
		} else if (n.kind == V_CHECKPOINT) {
			auto it = checkpoints.find(c.id);
			const bool have = it != checkpoints.end() && it->second.count({ n.at, n.step });
			// M47, R: one given to this node a while ago is still on its way: neither read and sent again nor
			// said not to be here
			const auto given = std::make_tuple(c.id, n.at, n.step, src);
			auto g = checkpoints_given.find(given);
			if (have && g != checkpoints_given.end() && now < g->second) {
				coming = true;
				continue;
			}
			if (have) {	// X13: read off the loop, once for whoever pulls it meanwhile; sent when read
				read_checkpoint(c.id, n.at, n.step).to.insert(src);
				coming = true;
				continue;
			}
		} else {
			auto it = c.kept.vals.find(n);
			if (it != c.kept.vals.end()) {
				if (in_flight(it->second, src))	// M47, R: neither sent again nor said not to be here
					continue;
				late(it->second.mine, std::max(it->second.born, it->second.out), it->second.data.size());
				give(value_msg(c, n, it->second), true);
				gone_to(it->second, src);
				continue;
			}
			if (n.kind == V_PARTIAL && n.at >= 0 && n.at < lay.S) {
				const Name s{ V_SUM, n.allreduce, lay.stage(n.at), n.step };
				it = c.kept.vals.find(s);
				if (it != c.kept.vals.end()) {
					if (n.at == shard)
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
	if ((nots.empty() && !coming) || src >= lay.N)
		return;
	counts.said_no += !nots.empty();
	counter++;
	Msg a = msg(K_RECORD, c.id, c.attempt);
	a.h.flags = REC_NO;
	a.data = pack_record(record(false), nots);
	answer(src, std::move(a), false);
}

// the values this request waits for now
std::vector<Name> NodeProtocol::wanted(const RequestState &c) const
{
	std::vector<Name> out;
	if (fetching(c) && own_checkpoint(c) != fetch_step(c))	// the checkpoint the attempt starts from (M45), unless
		out.push_back(Name{ V_CHECKPOINT, 0, shard, fetch_step(c) });	// its own (being read: X13)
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
	if (n.kind == V_CHECKPOINT)
		return directory.checkpoint_holders(n.at);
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
	auto it = c.wait.no.find(n);
	if (n.kind == V_CHECKPOINT) {		// every node that can hold it and is there has said it has not
		if (it == c.wait.no.end())
			return false;
		for (int x : targets(c, n, true))
			if (x < lay.N && there(x) && !it->second.count(x))
				return false;
		return true;
	}
	if (n.kind != V_PARTIAL && n.kind != V_HIDDEN)
		return false;
	if (it == c.wait.no.end())
		return false;
	bool passed = false;
	for (int x : targets(c, n, true)) {
		if (x >= lay.N || !there(x))
			continue;
		auto a = it->second.find(x);
		if (a == it->second.end())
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

// M50: a value that has been made in this attempt already, as this node knows: the last stage has
// done its step, or the record of a node of the stage that makes it, or of a later stage, says that
// node has done the step (a token: the last stage makes it). Its pushes are behind it. M51: a partial sum
// of an all-reduce that a node of this stage, computing that step, said has its sum: its pushes are behind
// it too (they missed a node that comes to the front of a step that stopped half done, or one its
// pusher did not know of yet: each all-reduce before is waited for otherwise).
bool NodeProtocol::made(const RequestState &c, const Name &n) const
{
	if (n.kind == V_PARTIAL && n.step == c.heard.told_step && n.allreduce < c.heard.told_allreduces)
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
// Values made long ago are pulled at once (M50): waiting for their pushes is waiting for nothing.
// The rest are pulled after the wait (tick_request); either is pulled again on the same terms.
void NodeProtocol::wait_for(RequestState &c)
{
	std::vector<Name> w = wanted(c);
	if (w != c.wait.block) {
		c.wait.block = std::move(w);
		unblock(c);
	}
	if (!c.wait.block.empty() && !c.wait.t_pulled && !c.wait.wide &&
	    std::all_of(c.wait.block.begin(), c.wait.block.end(), [&](const Name &n) { return made(c, n); })) {
		counts.pulls_at_once++;
		pull(c);
	}
}

void NodeProtocol::pull(RequestState &c)
{
	std::map<int, std::vector<Name>> by;
	for (const Name &n : c.wait.block)
		for (int x : targets(c, n, c.wait.wide || n.kind == V_REQ))
			by[x].push_back(n);
	for (auto &[x, names] : by) {
		for (const Name &n : names) {
			counts.pulled_partials += n.kind == V_PARTIAL || n.kind == V_SUM;
			counts.pulled_inputs += n.kind == V_HIDDEN;
			counts.pulled_tokens += n.kind == V_TOKEN;
		}
		counts.pulls++;
		Msg m = msg(K_PULL, c.id, c.attempt);
		m.data = pack_names(names);
		ask_to(x, std::move(m));
	}
	c.wait.t_pulled = now;
	if (c.wait.wide && !c.wait.t_wide)
		c.wait.t_wide = now;
}

// R3: what this node made stays for steps_kept steps (a prompt's chunks: chunks_kept): each all-reduce's
// sum, what its stage hands on. What it took of a step done goes: the nodes that made it keep it.
void NodeProtocol::trim(RequestState &c)
{
	c.kept.trimmed = top(c);
	const int g = lay.stage(shard);
	for (auto it = c.kept.vals.begin(); it != c.kept.vals.end();) {
		const Name &n = it->first;
		const bool made = n.kind == V_SUM || (n.kind == V_HIDDEN && n.at == g);
		if (made ? n.step <= top(c) - keep_of(c, n.step, it->second.T) : n.step <= c.state.done)
			it = c.kept.vals.erase(it);
		else
			++it;
	}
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
