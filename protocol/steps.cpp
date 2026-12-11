// Steps (R2): a node that is ready, holds a request's state after step i - 1 and has step i's
// input computes step i. Every node of a shard does; none waits for another of its shard.
//
// A step's input: for stage 0 its tokens (a prompt's chunk from the request, a generated token
// from the step before), for the other stages what the stage before hands on. At each all-reduce the
// compute side gives this shard's partial sum and waits for the sum of the stage's; the protocol gathers
// the other shards' partial sums, has them added, and keeps the sum in their place (or takes the sum from a
// node that has it). A step waiting at an all-reduce does not hold up another request's step:
// the compute side takes them as independent (yielding, which is all that keeps several
// requests from deadlocking). In the last stage a step whose head runs has one more all-reduce: each
// shard's partial sum is the best token of its rows of the head, and the best of the partial sums is the step's
// token. So a node of the last stage whose state is beyond a step has that step's token.
//
// Stage 0 keeps to the steps in flight: it does not start step i before the last stage has done
// step i - steps_in_flight in this attempt. While tokens are generated that holds by itself (the
// next token comes of the last stage's step); it matters when the input is known ahead: a prompt
// of several chunks, a request recomputed.
#include <algorithm>

#include "protocol/node.h"

// how far the last stage is in this attempt: the tokens it made, or its nodes' own records
int32_t NodeProtocol::top(const RequestState &c) const
{
	int32_t t = c.top;
	for (const auto &[x, p] : c.peers)
		if (p.attempt == c.attempt && p.done != NO_STATE && directory[x].shard >= 0 &&
		    lay.last_stage(directory[x].shard))
			t = std::max(t, p.done);
	return t;
}

void NodeProtocol::advance(RequestState &c)
{
	if (!ready || !c.has_state || c.snapping)
		return;
	if (c.computing) {
		try_sum(c);
		return;
	}
	const int g = lay.stage(shard);
	const int32_t i = c.done + 1;
	Job j;
	if (g == 0) {
		if (!c.has_req || i > c.last)
			return;
		const bool chunk = i < c.M;
		if (i > top(c) + (chunk ? set.chunks_in_flight : set.steps_in_flight))	// the steps in flight
			return;
		if (i == 0 && set.n_pre > 0 && !admitted(c))	// M46: requests in their prompt at once
			return;
		j.pos = c.div.pos(i);
		j.T = c.div.T(i);
		j.final = c.div.final(i);
		if (chunk)
			j.tokens.assign(c.req.prompt.begin() + j.pos, c.req.prompt.begin() + j.pos + j.T);
		else {
			auto it = c.ys.find(i - 1);
			if (it == c.ys.end() || it->second.token == NO_TOKEN) {
				wait_for(c);
				return;
			}
			j.tokens = { it->second.token };
		}
	} else {
		auto it = c.vals.find(Name{ V_HIDDEN, 0, g - 1, i });
		if (it == c.vals.end()) {
			wait_for(c);
			return;
		}
		const Value &v = it->second;
		const size_t head = 8 + (size_t)v.T * 4;
		if (v.data.size() < head || v.pos != c.n_past) {
			logf("WRONG: request %u step %d: input at %d, the state at %d", c.id, i, v.pos, c.n_past);
			return;
		}
		j.pos = v.pos;
		j.T = v.T;
		j.final = v.final;
		j.tokens.resize(v.T);
		memcpy(j.tokens.data(), v.data.data() + 8, (size_t)v.T * 4);
		j.hidden.assign(v.data.begin() + head, v.data.end());
		c.vals.erase(it);	// used: the nodes that made it keep it
	}
	j.req_id = c.id;
	j.state_version = c.state_version;
	j.step = i;
	c.computing = true;
	c.step = i;
	c.step_pos = j.pos;
	c.step_T = j.T;
	c.step_final = j.final;
	c.step_tokens = j.tokens;
	c.allreduce = -1;
	c.allreduces_done = 0;
	cmp.compute(std::move(j));
}

void NodeProtocol::partial_out(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t step, uint32_t allreduce,
		    std::vector<char> &&partial)
{
	now = t;
	auto it = requests.find(req_id_);
	if (load_epoch_ != load_epoch || it == requests.end())
		return;
	RequestState &c = it->second;
	if (state_version != c.state_version || !c.computing || step != c.step)
		return;
	const Name n{ V_PARTIAL, (uint8_t)allreduce, shard, step };
	Value v;
	v.data = std::move(partial);
	v.pos = c.step_pos;
	v.T = c.step_T;
	v.mine = true;
	v.born = now;
	c.allreduce = (int)allreduce;
	push(c, n, c.vals[n] = std::move(v));
	try_sum(c);
}

// The all-reduce's sum is here, or every shard's partial sum of it (then they are added, and the sum is what is
// kept): the compute side goes on.
void NodeProtocol::try_sum(RequestState &c)
{
	if (!c.computing || c.allreduce < 0)
		return;
	const int g = lay.stage(shard);
	const uint32_t allreduce = (uint32_t)c.allreduce;
	const Name s{ V_SUM, (uint8_t)allreduce, g, c.step };
	auto sum = c.vals.find(s);
	if (sum == c.vals.end()) {
		for (int kk = 0; kk < lay.P; kk++)
			if (!c.vals.count(Name{ V_PARTIAL, (uint8_t)allreduce, lay.shard(g, kk), c.step })) {
				wait_for(c);
				return;
			}
		measure();
		std::vector<std::vector<char>> partials;
		for (int kk = 0; kk < lay.P; kk++) {
			std::vector<char> &d = c.vals[Name{ V_PARTIAL, (uint8_t)allreduce, lay.shard(g, kk), c.step }].data;
			partials.push_back(lay.shard(g, kk) == shard ? d : std::move(d));	// its own is kept, should they not add up
		}
		Value v;
		v.data = cmp.sum(c.id, c.step, allreduce, std::move(partials));
		if (v.data.empty()) {	// a partial sum that is not one of this all-reduce: the others' go, pulled again
			logf("WRONG: request %u step %d all-reduce %u: the partial sums do not add up", c.id, c.step, allreduce);
			for (int kk = 0; kk < lay.P; kk++)
				if (lay.shard(g, kk) != shard)
					c.vals.erase(Name{ V_PARTIAL, (uint8_t)allreduce, lay.shard(g, kk), c.step });
			wait_for(c);
			return;
		}
		v.pos = c.step_pos;
		v.T = c.step_T;
		sum = c.vals.emplace(s, std::move(v)).first;
	}
	if (!sum->second.mine) {	// this node's partial sum of it is computed now
		sum->second.mine = true;
		sum->second.born = now;
	}
	for (int kk = 0; kk < lay.P; kk++)
		c.vals.erase(Name{ V_PARTIAL, (uint8_t)allreduce, lay.shard(g, kk), c.step });
	c.allreduce = -1;
	c.allreduces_done = (int)allreduce + 1;
	cmp.sum_in(c.id, c.state_version, c.step, allreduce, std::vector<char>(sum->second.data));
}

void NodeProtocol::done(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t step, Done &&d)
{
	now = t;
	auto it = requests.find(req_id_);
	if (load_epoch_ != load_epoch || it == requests.end())
		return;
	RequestState &c = it->second;
	if (state_version != c.state_version || !c.computing || step != c.step)
		return;
	c.computing = false;
	c.allreduce = -1;
	c.allreduces_done = 0;
	c.done = step;
	c.n_past = c.step_pos + c.step_T;
	unblock(c);
	c.block.clear();
	const int g = lay.stage(shard);
	if (g < lay.G - 1) {		// what this stage hands on: the same bits on every shard of it
		Writer w;
		w.put<int32_t>(c.M);
		w.put<int32_t>(c.last);
		for (int32_t tok : c.step_tokens)
			w.put<int32_t>(tok);
		w.d.insert(w.d.end(), d.hidden.begin(), d.hidden.end());
		Value v;
		v.data = std::move(w.d);
		v.pos = c.step_pos;
		v.T = c.step_T;
		v.final = c.step_final;
		v.mine = true;
		v.born = now;
		const Name n{ V_HIDDEN, 0, g, step };
		push(c, n, c.vals[n] = std::move(v));
	} else		// the last stage: the step's token (a prompt's chunk before its last gives none)
		set_token(c, step, d.has_token ? d.token : NO_TOKEN, c.attempt, true);
	measure();
	trim(c);
	// a checkpoint (M45), not of a step older than the common checkpoint; a state asked for while the step ran
	if (checkpoint_step(c, step) && step >= c.common && usable(c))
		c.checkpointing = step;
	if ((c.checkpointing == step || !c.state_for.empty()) && !c.snapping && usable(c)) {
		c.snapping = true;
		cmp.snapshot(c.id, c.state_version);
		return;
	}
	advance(c);
}

// every tick: what nobody can need any more goes; the whole state asked for; what it waits for pulled
// for by name; a dead end found
void NodeProtocol::tick_request(RequestState &c)
{
	if (c.has_state && top(c) != c.trimmed)	// the last stage has gone on: what nobody can need goes
		trim(c);
	// A state that cannot go on is kept and said to be so, until a node of the same shard gives its
	// own, whole (state transfer), or a greater attempt comes (R6). A state so far behind the
	// last stage that the values of its next step have most likely gone asks too: that is a guess,
	// so it only asks (taking a state farther on loses nothing); it stays usable until it has
	// pulled the value and found its dead end. So does one that has waited a poll period while
	// a node of its shard is farther on: when everything has stopped (a shard without a node), the
	// nodes of a shard come to hold the same state of every request, and all but one can go.
	// M45: its own checkpoint, when it has none or one that cannot go on
	if (!c.has_state || c.stuck || behind(c))
		from_checkpoint(c);
	if (!c.has_state || c.stuck || behind(c) || lags(c)) {
		if (set.state_transfer && now - c.t_state_req >= lay.ns(set.wait_in_ms)) {
			c.t_state_req = now;
			Msg q = msg(K_STATE_REQ, c.id, c.attempt);
			q.h.step = (uint32_t)(c.has_state ? c.done : NO_STATE);	// only a state farther on is of use
			for (int x : holders(shard))
				ask_to(x, Msg(q));
		}
		if (!c.has_state && !fetching(c))
			return;
	}
	if (c.has_state)
		advance(c);
	wait_for(c);
	if (c.block.empty())
		return;
	const uint64_t wait = lay.ns(c.block[0].kind == V_PARTIAL ? set.partial_timeout_ms : set.wait_in_ms) + on_the_way(c);	// M47, W
	// The nodes near by that make a value are pulled from first. When none of them gives hope (it is not
	// there, or its record says the value will not come from it), everyone who can have it is pulled from.
	if (!c.wide && now - c.t_block >= wait)
		for (const Name &n : c.block) {
			if (n.kind == V_REQ)
				continue;
			bool hope = false;
			auto no = c.no.find(n);
			for (int x : targets(c, n, false)) {
				if (x >= lay.N || !there(x) || !makes(directory[x].shard, n))
					continue;
				bool gave_up = false;
				if (no != c.no.end()) {
					auto a = no->second.find(x);
					gave_up = a != no->second.end() && a->second != NOT_YET;
				}
				hope = hope || !gave_up;
			}
			if (!hope) {
				c.wide = true;
				c.t_pulled = 0;
				break;
			}
		}
	// a dead end is looked for once everyone who can have the value has had the time to answer
	if (!c.stuck && c.t_wide && now - c.t_wide >= wait)
		for (const Name &n : c.block)
			if (dead_end(c, n)) {
				c.stuck = true;
				c.t_unusable = now;
				logf("request %u: a dead end at step %d (attempt %llu): value %d.%d of %d, the last stage at %d", c.id, n.step,
				     (unsigned long long)attempt_count(c.attempt), n.kind, n.allreduce, n.at, top(c));
				break;
			}
	// pulled again and again: after the wait while only the nodes near by are pulled from; once
	// everyone is, each time twice as long after the last, up to once a poll period
	if (now - c.t_block >= wait && now - c.t_pulled >= (c.wide && c.t_pulled ? c.gap : wait)) {
		c.gap = c.wide ? std::min<uint64_t>(lay.ns(set.poll_ms), std::max<uint64_t>(wait, c.gap * 2)) : 0;
		pull(c);
	}
}

bool NodeProtocol::lags(const RequestState &c) const
{
	if (!c.has_state || c.block.empty() || now - c.t_block < lay.ns(set.poll_ms))
		return false;
	for (const auto &[x, p] : c.peers)
		if (x != id && directory[x].shard == shard && directory[x].ready && there(x) && p.attempt == c.attempt &&
		    p.usable && p.done > c.done)
			return true;
	return false;
}

// State transfer: a node without a usable state of a request asks the nodes of its own
// shard for theirs; one whose state is usable gives it whole, taken between two steps.
void NodeProtocol::state_req_msg(RequestState &c, const Msg &m)
{
	if (!set.state_transfer || m.h.src >= lay.N || !usable(c))
		return;
	if (m.h.from != shard || c.done <= (int32_t)m.h.step)	// not of this shard; or it is as far as this node
		return;
	c.state_for[m.h.src] = via;
	if (!c.snapping && !c.computing) {
		c.snapping = true;
		cmp.snapshot(c.id, c.state_version);
	}
}

void NodeProtocol::snapshot_ready(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version, int32_t n_past,
			  std::vector<char> &&blob)
{
	now = t;
	auto it = requests.find(req_id_);
	if (load_epoch_ != load_epoch || it == requests.end() || state_version != it->second.state_version)
		return;
	RequestState &c = it->second;
	c.snapping = false;
	const bool now_ = usable(c) && n_past == c.n_past && !c.computing, transfer = now_ && !c.state_for.empty();
	if (c.checkpointing == c.done && now_)
		checkpoint_ready(c, transfer ? std::vector<char>(blob) : std::move(blob));	// a copy only if a snapshot is asked too
	c.checkpointing = NO_STATE;
	if (transfer) {
		Msg m = msg(K_STATE, c.id, c.attempt);
		m.h.to = shard;
		m.h.step = (uint32_t)c.done;
		m.data = pack_snapshot(state_of(c, INT32_MAX, std::move(blob)));	// with every token it has
		for (const auto &[x, through] : c.state_for)
			answer_via(x, through, Msg(m), true);
	}
	c.state_for.clear();
	advance(c);
}

void NodeProtocol::state_msg(RequestState &c, const Msg &m)
{
	const int32_t d = (int32_t)m.h.step;
	if (!set.state_transfer || !ready || m.h.to != shard || m.h.attempt != c.attempt)
		return;
	if (c.has_state && !((c.stuck || behind(c) || lags(c)) && d > c.done))
		return;
	Snapshot s;
	if (!unpack_snapshot(m.data, s))
		return;
	logf("request %u: takes node %d's state at step %d (had %s)", c.id, m.h.src, d,
	     !c.has_state ? "none" : c.stuck ? "one it could not go on from" : "one less far");
	take_state(c, d, std::move(s));
}

// what a state is made of, with the tokens up to step `upto`
Snapshot NodeProtocol::state_of(const RequestState &c, int32_t upto, std::vector<char> &&blob) const
{
	Snapshot s;
	s.M = c.M;
	s.last = c.last;
	s.n_past = c.n_past;
	for (const auto &[st, y] : c.ys)
		if (st <= upto && y.token != NO_TOKEN)
			s.tokens.push_back({ st, y.token });
	s.blob = std::move(blob);
	return s;
}

// The state after step `step` replaces whatever this node had of the request; the compute side
// is given its blob, and the steps after it go on
void NodeProtocol::take_state(RequestState &c, int32_t step, Snapshot &&s)
{
	if (c.has_state || c.computing)
		cmp.forget(c.id);
	c.state_version++;
	c.has_state = true;
	c.computing = c.snapping = false;
	c.checkpointing = NO_STATE;
	c.allreduce = -1;
	c.allreduces_done = 0;
	c.done = step;
	c.n_past = s.n_past;
	c.block.clear();
	unblock(c);
	c.state_for.clear();
	shape_in(c, s.M, s.last);
	for (const auto &[st, tok] : s.tokens)
		set_token(c, st, tok, 0, false);
	cmp.restore(c.id, c.state_version, c.n_past, std::move(s.blob));
	trim(c);
	advance(c);
}

// the compute side could not keep the state (a blob that is not one of its shard, a step that
// failed): as if it had none
void NodeProtocol::lost(uint64_t t, uint32_t load_epoch_, uint32_t req_id_, uint32_t state_version)
{
	now = t;
	auto it = requests.find(req_id_);
	if (load_epoch_ != load_epoch || it == requests.end() || state_version != it->second.state_version)
		return;
	logf("request %u: the compute side lost its state at step %d", req_id_, it->second.done);
	drop_state(it->second);
}

std::string NodeProtocol::describe_wait(const RequestState &c) const
{
	std::string w;
	for (const Name &b : c.block) {
		char one[64];
		snprintf(one, sizeof(one), " %d.%d@%d/%d[", b.kind, b.allreduce, b.at, b.step);
		w += one;
		auto no = c.no.find(b);
		if (no != c.no.end())
			for (const auto &[x, a] : no->second)
				w += std::to_string(x) + ":" + std::to_string((int)a) + " ";
		w += "]";
		if (w.size() > 300) {
			w += " ...";
			break;
		}
	}
	char buf[512];
	snprintf(buf, sizeof(buf), "attempt %llu step %d%s (%s%s%s, all-reduce %d, last stage at %d, waits for%s)",
		 (unsigned long long)attempt_count(c.attempt), c.done, c.has_state ? "" : " (no state)",
		 c.computing ? "computing" : "between steps", c.wide ? ", pulling from everyone" : "", c.stuck ? ", at a dead end" : "",
		 c.allreduce, top(c), w.c_str());
	return buf;
}
