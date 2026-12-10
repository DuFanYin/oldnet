// Steps (R2): a node that is ready, holds a conversation's state after step i - 1 and has step i's
// input computes step i. Every node of a seat does; none waits for another of its seat.
//
// A step's input: for group 0 its tokens (a prompt's segment from the request, a generated token
// from the step before), for the other groups what the group before hands on. At each sync the
// compute side gives this seat's partial sum and waits for the sum of the group's; the core gathers
// the other seats' parts, has them added, and keeps the sum in their place (or takes the sum from a
// node that has it). A step waiting at a sync does not hold up another conversation's step:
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

#include "swarm/core/core.h"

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
		if (i == 0 && set.n_pre > 0 && !admitted(c))	// M46: conversations in their prompt at once
			return;
		j.pos = c.div.pos(i);
		j.T = c.div.T(i);
		j.final = c.div.final(i);
		if (segment)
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
			logf("WRONG: conversation %u step %d: input at %d, the state at %d", c.id, i, v.pos, c.n_past);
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
	c.nsync = 0;
	cmp.compute(std::move(j));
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

// The sync's sum is here, or every seat's part of it (then they are added, and the sum is what is
// kept): the compute side goes on.
void Core::try_sum(Conv &c)
{
	if (!c.computing || c.sync < 0)
		return;
	const int g = lay.group(seat);
	const uint32_t sync = (uint32_t)c.sync;
	const Name s{ V_SUM, (uint8_t)sync, g, c.step };
	auto sum = c.vals.find(s);
	if (sum == c.vals.end()) {
		for (int kk = 0; kk < lay.P; kk++)
			if (!c.vals.count(Name{ V_PART, (uint8_t)sync, lay.seat(g, kk), c.step })) {
				wait_for(c);
				return;
			}
		measure();
		std::vector<std::vector<char>> parts;
		for (int kk = 0; kk < lay.P; kk++) {
			std::vector<char> &d = c.vals[Name{ V_PART, (uint8_t)sync, lay.seat(g, kk), c.step }].data;
			parts.push_back(lay.seat(g, kk) == seat ? d : std::move(d));	// its own is kept, should they not add up
		}
		Value v;
		v.data = cmp.sum(c.id, c.step, sync, std::move(parts));
		if (v.data.empty()) {	// a part that is not one of this sync: the others' go, asked for again
			logf("WRONG: conversation %u step %d sync %u: the parts do not add up", c.id, c.step, sync);
			for (int kk = 0; kk < lay.P; kk++)
				if (lay.seat(g, kk) != seat)
					c.vals.erase(Name{ V_PART, (uint8_t)sync, lay.seat(g, kk), c.step });
			wait_for(c);
			return;
		}
		v.pos = c.step_pos;
		v.T = c.step_T;
		sum = c.vals.emplace(s, std::move(v)).first;
	}
	if (!sum->second.mine) {	// this node's part of it is computed now
		sum->second.mine = true;
		sum->second.born = now;
	}
	for (int kk = 0; kk < lay.P; kk++)
		c.vals.erase(Name{ V_PART, (uint8_t)sync, lay.seat(g, kk), c.step });
	c.sync = -1;
	c.nsync = (int)sync + 1;
	cmp.sum_in(c.id, c.gen, c.step, sync, std::vector<char>(sum->second.data));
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
	c.nsync = 0;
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
	measure();
	trim(c);
	// a save (M45), not of a step older than the common save; a state asked for while the step ran
	if (save_step(c, step) && step >= c.common && usable(c))
		c.saving = step;
	if ((c.saving == step || !c.snap_for.empty()) && !c.snapping && usable(c)) {
		c.snapping = true;
		cmp.snapshot(c.id, c.gen);
		return;
	}
	advance(c);
}

// every tick: what nobody can need any more goes; the whole state asked for; what it waits for asked
// for by name; a dead end found
void Core::tick_conv(Conv &c)
{
	if (c.has_state && top(c) != c.trimmed)	// the last group has gone on: what nobody can need goes
		trim(c);
	// A state that cannot go on is kept and said to be so, until a node of the same seat gives its
	// own, whole (the snapshot layer), or a greater round comes (R6). A state so far behind the
	// last group that the values of its next step have most likely gone asks too: that is a guess,
	// so it only asks (taking a state farther on loses nothing); it stays usable until it has
	// asked for the value and found its dead end. So does one that has waited an ask period while
	// a node of its seat is farther on: when everything has stopped (a seat without a node), the
	// nodes of a seat come to hold the same state of every conversation, and all but one can go.
	// M45: its own save, when it has none or one that cannot go on
	if (!c.has_state || c.stuck || behind(c))
		from_save(c);
	if (!c.has_state || c.stuck || behind(c) || lags(c)) {
		if (set.snapshot && now - c.t_snapreq >= lay.ns(set.wait_in_ms)) {
			c.t_snapreq = now;
			Msg q = msg(K_SNAPREQ, c.id, c.round);
			q.h.step = (uint32_t)(c.has_state ? c.done : NO_STATE);	// only a state farther on is of use
			for (int x : holders(seat))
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
	const uint64_t wait = lay.ns(c.block[0].kind == V_PART ? set.wait_part_ms : set.wait_in_ms) + on_the_way(c);	// M47, W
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
				logf("conversation %u: a dead end at step %d (round %llu): value %d.%d of %d, the last group at %d", c.id, n.step,
				     (unsigned long long)round_count(c.round), n.kind, n.sync, n.at, top(c));
				break;
			}
	// asked again and again: after the wait while only the nodes near by are asked; once everyone
	// is asked, each time twice as long after the last, up to once an ask period
	if (now - c.t_block >= wait && now - c.t_asked >= (c.wide && c.t_asked ? c.gap : wait)) {
		c.gap = c.wide ? std::min<uint64_t>(lay.ns(set.ask_ms), std::max<uint64_t>(wait, c.gap * 2)) : 0;
		ask(c);
	}
}

bool Core::lags(const Conv &c) const
{
	if (!c.has_state || c.block.empty() || now - c.t_block < lay.ns(set.ask_ms))
		return false;
	for (const auto &[x, p] : c.peers)
		if (x != id && dir[x].seat == seat && dir[x].ready && there(x) && p.round == c.round && p.usable && p.done > c.done)
			return true;
	return false;
}

// The snapshot layer: a node without a usable state of a conversation asks the nodes of its own
// seat for theirs; one whose state is usable gives it whole, taken between two steps.
void Core::snapreq_msg(Conv &c, const Msg &m)
{
	if (!set.snapshot || m.h.src >= lay.N || !usable(c))
		return;
	if (m.h.from != seat || c.done <= (int32_t)m.h.step)	// not of this seat; or it is as far as this node
		return;
	c.snap_for[m.h.src] = via;
	if (!c.snapping && !c.computing) {
		c.snapping = true;
		cmp.snapshot(c.id, c.gen);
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
	const bool now_ = usable(c) && n_past == c.n_past && !c.computing, snap = now_ && !c.snap_for.empty();
	if (c.saving == c.done && now_)
		saved(c, snap ? std::vector<char>(blob) : std::move(blob));	// a copy only if a snapshot is asked too
	c.saving = NO_STATE;
	if (snap) {
		Msg m = msg(K_SNAPSHOT, c.id, c.round);
		m.h.to = seat;
		m.h.step = (uint32_t)c.done;
		m.data = pack_save(state_of(c, INT32_MAX, std::move(blob)));	// with every token it has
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
	if (c.has_state && !((c.stuck || behind(c) || lags(c)) && d > c.done))
		return;
	Save s;
	if (!unpack_save(m.data, s))
		return;
	logf("conversation %u: takes node %d's state at step %d (had %s)", c.id, m.h.src, d,
	     !c.has_state ? "none" : c.stuck ? "one it could not go on from" : "one less far");
	take_state(c, d, std::move(s));
}

// what a state is made of, with the tokens up to step `upto`
Save Core::state_of(const Conv &c, int32_t upto, std::vector<char> &&blob) const
{
	Save s;
	s.M = c.M;
	s.last = c.last;
	s.n_past = c.n_past;
	for (const auto &[st, y] : c.ys)
		if (st <= upto && y.token != NO_TOKEN)
			s.tokens.push_back({ st, y.token });
	s.blob = std::move(blob);
	return s;
}

// The state after step `step` replaces whatever this node had of the conversation; the compute side
// is given its blob, and the steps after it go on
void Core::take_state(Conv &c, int32_t step, Save &&s)
{
	if (c.has_state || c.computing)
		cmp.forget(c.id);
	c.gen++;
	c.has_state = true;
	c.computing = c.snapping = false;
	c.saving = NO_STATE;
	c.sync = -1;
	c.nsync = 0;
	c.done = step;
	c.n_past = s.n_past;
	c.block.clear();
	unblock(c);
	c.snap_for.clear();
	shape_in(c, s.M, s.last);
	for (const auto &[st, tok] : s.tokens)
		set_token(c, st, tok, 0, false);
	cmp.restore(c.id, c.gen, c.n_past, std::move(s.blob));
	trim(c);
	advance(c);
}

// the compute side could not keep the state (a blob that is not one of its seat, a step that
// failed): as if it had none
void Core::lost(uint64_t t, uint32_t ep, uint32_t conv_, uint32_t gen)
{
	now = t;
	auto it = convs.find(conv_);
	if (ep != epoch || it == convs.end() || gen != it->second.gen)
		return;
	logf("conversation %u: the compute side lost its state at step %d", conv_, it->second.done);
	drop_state(it->second);
}

std::string Core::describe_wait(const Conv &c) const
{
	std::string w;
	for (const Name &b : c.block) {
		char one[64];
		snprintf(one, sizeof(one), " %d.%d@%d/%d[", b.kind, b.sync, b.at, b.step);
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
	snprintf(buf, sizeof(buf), "round %llu step %d%s (%s%s%s, sync %d, last group at %d, waits for%s)",
		 (unsigned long long)round_count(c.round), c.done, c.has_state ? "" : " (no state)",
		 c.computing ? "computing" : "between steps", c.wide ? ", asking everyone" : "", c.stuck ? ", at a dead end" : "",
		 c.sync, top(c), w.c_str());
	return buf;
}
