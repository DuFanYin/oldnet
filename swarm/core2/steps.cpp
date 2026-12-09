// Steps (R2): a node that is ready, holds a conversation's state after step i - 1 and has step i's
// input computes step i. Every node of a seat does; none waits for another of its seat.
//
// A step's input: for group 0 its tokens (a prompt's segment from the request, a generated token
// from the step before), for the other groups what the group before hands on. At each sync the
// compute side gives this seat's partial sum and waits for the sum of the group's; the core gathers
// the other seats' parts. A step waiting at a sync does not hold up another conversation's step:
// the compute side takes them as independent (yielding, which is all that keeps several
// conversations from deadlocking). In the last group a step whose head runs has one more sync: each
// seat's part is the best token of its rows of the head, and the best of the parts is the step's
// token. So a node of the last group whose state is beyond a step has that step's token.
//
// Group 0 keeps to the steps in flight: it does not start step i before the last group has done
// step i - W in this round. While tokens are generated that holds by itself (the next token comes
// of the last group's step); it matters when the input is known ahead: a prompt of several
// segments, a conversation started over.
#include <algorithm>

#include "swarm/core2/core.h"

// how far the last group is in this round: the tokens it made, or its nodes' own records
int32_t Core::top(const Conv &c) const
{
	int32_t t = c.top;
	for (const auto &[x, p] : c.peers)
		if (p.round == c.round && p.done != NO_STATE && dir[x].seat >= 0 && lay.last_group(dir[x].seat))
			t = std::max(t, p.done);
	return t;
}

void Core::advance(Conv &c)
{
	if (!ready || !c.has_state || c.snapping)
		return;
	if (c.computing) {
		try_sum(c);
		return;
	}
	const int g = lay.group(seat);
	const int32_t i = c.done + 1;
	Job j;
	if (g == 0) {
		if (!c.has_req || i > c.last)
			return;
		const bool segment = i < c.M;
		if (i > top(c) + (segment ? set.W_seg : set.W))	// the steps in flight
			return;
		j.pos = c.div.pos(i);
		j.T = c.div.T(i);
		j.final = c.div.final(i);
		if (segment)
			j.tokens.assign(c.req.prompt.begin() + j.pos, c.req.prompt.begin() + j.pos + j.T);
		else {
			auto it = c.ys.find(i - 1);
			if (it == c.ys.end() || it->second.token == NO_TOKEN)
				return;
			j.tokens = { it->second.token };
		}
	} else {
		auto it = c.vals.find(Name{ V_HIDDEN, 0, g - 1, i });
		if (it == c.vals.end())
			return;
		const Value &v = it->second;
		const size_t head = 8 + (size_t)v.T * 4;
		if (v.data.size() < head || v.pos != c.n_past) {
			logf("WRONG: conversation %u step %d: input at %d, the state at %d", c.id, i, v.pos, c.n_past);
			return;
		}
		j.pos = v.pos;
		j.T = v.T;
		j.final = v.final;
		j.tokens.resize(v.T);
		memcpy(j.tokens.data(), v.data.data() + 8, (size_t)v.T * 4);
		j.hidden.assign(v.data.begin() + head, v.data.end());
	}
	j.conv = c.id;
	j.gen = c.gen;
	j.step = i;
	c.computing = true;
	c.step = i;
	c.step_pos = j.pos;
	c.step_T = j.T;
	c.step_final = j.final;
	c.step_tokens = j.tokens;
	c.sync = -1;
	io.compute(std::move(j));
}

void Core::part_out(uint64_t t, uint32_t ep, uint32_t conv_, uint32_t gen, int32_t step, uint32_t sync,
		    std::vector<char> &&part)
{
	now = t;
	auto it = convs.find(conv_);
	if (ep != epoch || it == convs.end())
		return;
	Conv &c = it->second;
	if (gen != c.gen || !c.computing || step != c.step)
		return;
	const Name n{ V_PART, (uint8_t)sync, seat, step };
	Value v;
	v.data = std::move(part);
	v.pos = c.step_pos;
	v.T = c.step_T;
	v.mine = true;
	v.born = now;
	c.sync = (int)sync;
	push(c, n, c.vals[n] = std::move(v));
	try_sum(c);
}

// every seat's part of the sync is in: the compute side goes on
void Core::try_sum(Conv &c)
{
	if (!c.computing || c.sync < 0)
		return;
	const int g = lay.group(seat);
	std::vector<std::vector<char>> parts;
	for (int kk = 0; kk < lay.P; kk++) {
		auto it = c.vals.find(Name{ V_PART, (uint8_t)c.sync, lay.seat(g, kk), c.step });
		if (it == c.vals.end())
			return;
		parts.push_back(it->second.data);
	}
	const uint32_t sync = (uint32_t)c.sync;
	c.sync = -1;
	io.sum_in(c.id, c.gen, c.step, sync, std::move(parts));
}

void Core::done(uint64_t t, uint32_t ep, uint32_t conv_, uint32_t gen, int32_t step, Done &&d)
{
	now = t;
	auto it = convs.find(conv_);
	if (ep != epoch || it == convs.end())
		return;
	Conv &c = it->second;
	if (gen != c.gen || !c.computing || step != c.step)
		return;
	c.computing = false;
	c.sync = -1;
	c.done = step;
	c.n_past = c.step_pos + c.step_T;
	unblock(c);
	c.block.clear();
	const int g = lay.group(seat);
	if (g < lay.G - 1) {		// what this group hands on: the same bits on every seat of it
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
	} else		// the last group: the step's token (a prompt's segment before its last gives none)
		set_token(c, step, d.has_token ? d.token : NO_TOKEN, c.round, true);
	trim(c);
	if (!c.snap_for.empty() && !c.snapping && usable(c)) {	// a state asked for while the step ran
		c.snapping = true;
		io.snapshot(c.id, c.gen);
		return;
	}
	advance(c);
}

// every tick: is this node far behind its seat; the whole state asked for; what it waits for asked
// for by name; a dead end found
void Core::tick_conv(Conv &c)
{
	const bool was_far = c.far;
	c.far = false;
	if (c.has_state)
		for (int x : holders(seat)) {
			auto p = c.peers.find(x);
			if (there(x) && p != c.peers.end() && p->second.round == c.round && p->second.done != NO_STATE &&
			    p->second.done > c.done + keep_of(c, c.done + 1))
				c.far = true;
		}
	if (c.far && !was_far)
		c.t_unusable = now;
	// R6: a state that cannot go on is dropped, to wait for the next round. With the snapshot
	// layer it is kept until a node of the same seat gives its own, whole.
	if (!set.snapshot && c.has_state && (c.stuck || c.far)) {
		logf("conversation %u: drops its state at step %d (%s)", c.id, c.done, c.far ? "far behind" : "a dead end");
		drop_state(c);
	}
	if (!c.has_state || c.stuck || c.far) {
		if (set.snapshot && now - c.t_snapreq >= lay.ns(set.wait_in_ms)) {
			c.t_snapreq = now;
			for (int x : holders(seat))
				ask_to(x, msg(K_SNAPREQ, c.id, c.round));
		}
		if (!c.has_state)
			return;
	}
	advance(c);
	std::vector<Name> w = wanted(c);
	if (w != c.block) {
		c.block = std::move(w);
		unblock(c);
	}
	if (c.block.empty())
		return;
	const uint64_t wait = lay.ns(c.block[0].kind == V_PART ? set.wait_part_ms : set.wait_in_ms);
	// The nodes near by that make a value are asked first. When none of them gives hope (it is not
	// there, or its record says the value will not come from it), everyone who can have it is asked.
	if (!c.wide && now - c.t_block >= wait)
		for (const Name &n : c.block) {
			if (n.kind == V_REQ)
				continue;
			bool hope = false;
			auto no = c.no.find(n);
			for (int x : targets(c, n, false)) {
				if (x >= lay.N || !there(x) || !makes(dir[x].seat, n))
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
				c.t_asked = 0;
				break;
			}
		}
	// a dead end is looked for once everyone who can have the value has had the time to answer
	if (!c.stuck && c.t_wide && now - c.t_wide >= wait)
		for (const Name &n : c.block)
			if (dead_end(c, n)) {
				c.stuck = true;
				c.t_unusable = now;
				logf("conversation %u: a dead end at step %d (round %llu)", c.id, n.step, (unsigned long long)c.round);
				break;
			}
	if (now - c.t_block >= wait && now - c.t_asked >= wait)
		ask(c);
}

// The snapshot layer: a node without a usable state of a conversation asks the nodes of its own
// seat for theirs; one whose state is usable gives it whole, taken between two steps.
void Core::snapreq_msg(Conv &c, const Msg &m)
{
	if (!set.snapshot || m.h.src >= lay.N || !usable(c))
		return;
	c.snap_for[m.h.src] = via;
	if (!c.snapping && !c.computing) {
		c.snapping = true;
		io.snapshot(c.id, c.gen);
	}
}

void Core::snapshot_ready(uint64_t t, uint32_t ep, uint32_t conv_, uint32_t gen, int32_t n_past,
			  std::vector<char> &&blob)
{
	now = t;
	auto it = convs.find(conv_);
	if (ep != epoch || it == convs.end() || gen != it->second.gen)
		return;
	Conv &c = it->second;
	c.snapping = false;
	if (usable(c) && n_past == c.n_past) {
		Msg m = msg(K_SNAPSHOT, c.id, c.round);
		m.h.to = seat;
		m.h.step = (uint32_t)c.done;
		m.h.pos = n_past;
		Writer w;
		w.put<int32_t>(c.M);
		w.put<int32_t>(c.last);
		w.put<int32_t>((int32_t)c.ys.size());
		for (const auto &[st, y] : c.ys) {	// the tokens come with the state
			w.put<int32_t>(st);
			w.put<int32_t>(y.token);
		}
		w.d.insert(w.d.end(), blob.begin(), blob.end());
		m.data = std::move(w.d);
		for (const auto &[x, through] : c.snap_for)
			answer_via(x, through, Msg(m), true);
	}
	c.snap_for.clear();
	advance(c);
}

void Core::snapshot_msg(Conv &c, const Msg &m)
{
	const int32_t d = (int32_t)m.h.step;
	if (!set.snapshot || !ready || m.h.to != seat || m.h.round != c.round)
		return;
	if (c.has_state && !((c.stuck || c.far) && d > c.done))
		return;
	Reader r(m.data);
	const int32_t M = r.get<int32_t>(), last = r.get<int32_t>(), n = r.get<int32_t>();
	if (!r.ok || n < 0 || (size_t)n * 8 > r.left)
		return;
	logf("conversation %u: takes node %d's state at step %d (had %s)", c.id, m.h.src, d,
	     c.has_state ? "one it could not go on from" : "none");
	if (c.has_state || c.computing)
		io.forget(c.id);
	c.gen++;
	c.has_state = true;
	c.computing = c.snapping = false;
	c.sync = -1;
	c.done = d;
	c.n_past = m.h.pos;
	c.far = false;
	c.block.clear();
	unblock(c);
	c.snap_for.clear();
	shape_in(c, M, last);
	for (int32_t i = 0; i < n; i++) {
		const int32_t st = r.get<int32_t>(), tok = r.get<int32_t>();
		set_token(c, st, tok, 0, false);
	}
	io.restore(c.id, c.gen, c.n_past, std::vector<char>(r.p, r.p + r.left));
	trim(c);
	advance(c);
}
