// Saves (the design notes, section 15, M45): a conversation started over goes on from a
// step every seat has a save of, not from the empty state.
//
// A save X(q, i) is seat q's state after step i, with the conversation's tokens up to that step.
// Values are fixed (L1), so a save does not depend on the round it was taken in. The saves are
// taken at the prompt's last step and every Settings::save_every generated tokens after it, by
// every node of the seat that does the step, and kept by the nodes that store the seat's share: a
// seat's nodes all gone is what makes a start-over needed, so the save has to leave the seat. The
// seat's pusher sends it to them; a save lost on the way is one less copy (a matter of budget).
//
// A node tells its client the saves it holds (with its record, in answer to a poll, like the shares
// it stores). The client's common save is the greatest step every seat has a save of on a node it
// heard from; it tells the nodes in its poll, and they drop the saves older than the greatest
// common save they heard: the evidence that a save is no longer needed comes from the one who needs
// it. A client starts over from its common save, or from the empty state when that is older than the
// common save it has told (those saves may be gone already). The round carries the step it starts
// from (make_round). The common save belongs to a round (M48): a start-over sets the client's to the
// new round's start, and so does a node that hears of the round; a node takes it only from a poll of
// its round. A save the client announced may have gone with the last node that held it, and the
// start-over that found so must not be undone by nodes still going by it.
//
// A node that hears of a round that starts from step s takes its own save X(q, s) if it holds it;
// otherwise it asks for it by name (V_SAVE) from the nodes that store the seat's share and from those
// of its seat, and takes a node of its seat's state (the snapshot layer) as before. Meanwhile its
// record says its state is usable. When every node that can have the save and is there has said it
// has not, the save is at a dead end: its record says unusable, and the client starts over again. In
// the middle of a round, a node without a state takes its own latest save of its seat between the
// round's start and the last group's step: near the front it catches up without a start-over.
// Lacking one, it asks for the save of the round's start or of the common save it heard, the later
// (a save's push may have been lost: a node must not depend on it).
#include <algorithm>

#include "swarm/core2/core.h"

// a save is taken after the prompt's last step and every save_every generated tokens after it; not
// after the conversation's last step (nothing comes after it)
bool Core::save_step(const Conv &c, int32_t i) const
{
	if (set.save_every <= 0 || c.M < 1 || i < c.M - 1 || i >= c.last)
		return false;
	return (i - (c.M - 1)) % set.save_every == 0;
}

// the nodes that can hold seat q's saves: those that store its share, and those on it
std::vector<int> Core::save_holders(int32_t q) const
{
	std::vector<int> out;
	for (int n = 0; n < lay.N; n++)
		if (n != id && (dir[n].seat == q || lay.stores[n].count(q)))
			out.push_back(n);
	return out;
}

void Core::keep_save(uint32_t conv_, int32_t q, int32_t step, const std::vector<char> &data)
{
	auto &m = saves[conv_];
	if (m.count({ q, step }))
		return;
	io.save_put(conv_, q, step, data);
	m[{ q, step }] = now;
}

void Core::drop_saves(uint32_t conv_, int32_t below)
{
	auto it = saves.find(conv_);
	if (it == saves.end())
		return;
	for (auto s = it->second.begin(); s != it->second.end();) {
		if (s->first.second < below) {
			io.save_drop(conv_, s->first.first, s->first.second);
			s = it->second.erase(s);
		} else
			++s;
	}
	if (it->second.empty())
		saves.erase(it);
}

// The snapshot for a save is in: kept here, and sent to the nodes off the seat that store its share
void Core::saved(Conv &c, std::vector<char> &&blob)
{
	Save s;
	s.M = c.M;
	s.last = c.last;
	s.n_past = c.n_past;
	for (const auto &[st, y] : c.ys)
		if (st <= c.done && y.token != NO_TOKEN)
			s.tokens.push_back({ st, y.token });
	s.blob = std::move(blob);
	std::vector<char> data = pack_save(s);
	keep_save(c.id, seat, c.done, data);
	if (!pusher(c))
		return;
	Msg m = msg(K_SAVE, c.id, c.round);
	m.h.to = seat;
	m.h.step = (uint32_t)c.done;
	m.data = std::move(data);
	for (int n = 0; n < lay.N; n++)
		if (n != id && dir[n].seat != seat && lay.stores[n].count(seat))
			to(n, Msg(m), true);
}

// a save came: pushed to this node as one that stores the seat's share, or the answer to its asking
void Core::save_msg(Conv &c, const Msg &m)
{
	const int32_t q = m.h.to, step = (int32_t)m.h.step;
	if (q < 0 || q >= lay.S || step < 0)
		return;
	if (step >= c.common && (stores.count(q) || q == seat))
		keep_save(c.id, q, step, m.data);
	if (fetching(c) && q == seat && step == fetch_step(c))
		restore_save(c, step, m.data, m.h.src);
}

// A node without a state takes its own latest save of its seat from the round's start up to the
// last group's step or the save it would ask for (at a round's start: the save the round starts
// from); so does one whose state
// cannot go on or is far behind, when the save is farther on (as it takes a snapshot)
bool Core::from_save(Conv &c)
{
	if (!ready || (c.has_state && !(c.stuck || behind(c))) || c.computing)
		return false;
	auto it = saves.find(c.id);
	if (it == saves.end())
		return false;
	const int32_t s = round_start(c.round), hi = std::max({ s, top(c), fetch_step(c) });
	int32_t best = NO_STATE;
	for (const auto &[k, t] : it->second)
		if (k.first == seat && k.second >= s && k.second <= hi)
			best = std::max(best, k.second);
	if (best == NO_STATE || (c.has_state && best <= c.done))
		return false;
	std::vector<char> data;
	if (!io.save_get(c.id, seat, best, data)) {
		logf("conversation %u: its save at step %d cannot be read", c.id, best);
		it->second.erase({ seat, best });
		return false;
	}
	restore_save(c, best, data, -1);
	return c.has_state;
}

void Core::restore_save(Conv &c, int32_t step, const std::vector<char> &data, int from)
{
	Save s;
	if (!unpack_save(data, s))
		return;
	logf("conversation %u: starts from %s save at step %d", c.id, from < 0 ? "its own" : ("node " + std::to_string(from) + "'s").c_str(),
	     step);
	if (c.has_state || c.computing)
		io.forget(c.id);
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
	io.restore(c.id, c.gen, c.n_past, std::move(s.blob));
	if (from >= 0)		// a node on the seat stores its share: it keeps the save it fetched
		keep_save(c.id, seat, step, data);
	trim(c);
	advance(c);
}

// saves of a conversation that has gone, or that this node does not know (it restarted): they go
// after Settings::expire_s from when they were put
void Core::expire_saves()
{
	const uint64_t life = (uint64_t)(set.expire_s * 1e9);
	for (auto it = saves.begin(); it != saves.end();) {
		if (convs.count(it->first)) {
			++it;
			continue;
		}
		for (auto s = it->second.begin(); s != it->second.end();) {
			if (now - s->second > life) {
				io.save_drop(it->first, s->first.first, s->first.second);
				s = it->second.erase(s);
			} else
				++s;
		}
		it = it->second.empty() ? saves.erase(it) : std::next(it);
	}
}
