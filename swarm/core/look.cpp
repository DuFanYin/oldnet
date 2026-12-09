// Reconciliation (membership.h; the design notes, section 10): the one rule of recovery. A
// seat's entry should be what its members say they do. A node that has to do with a seat looks at it:
// each member of its entry is checked (probed with the seat, so that the two nodes' entries of it are
// settled on the way; through witnesses if it does not answer), and what the members said is compared
// with the entry (assess, view.h):
//   - members out, one doing the seat: the entry without them is written by its first member, the
//     first one doing it. This node, if that is it (a primary drops a copy; a copy takes over); else
//     that node is given a hint, and looks itself: nobody writes on what another found.
//   - no member doing it: the seat is lost. Its candidates are given a hint, each keeps a claim, and
//     the first of them free to writes itself in (claim.cpp).
// Who looks, and when: a member, when a member it works with is quiet (a copy its primary, a primary
// its copies); a node of Data's waiting on the seat too long; a node storing the seat's share, every
// STORED_BEATS; a candidate, at its claim's turn; a node given a hint. All of these are hints in the
// end: a look is repeated by whoever still sees the difference, and nothing depends on one message.
// Only verdicts of checks finished since the look began are read, and one entry is not looked at
// again within RETRY_BEATS.
#include "swarm/core/core.h"

// what node n says it does for seat q, by a check finished since `since`; none yet: no value
std::optional<Said> Membership::said(int n, int q, uint64_t since) const
{
	if (n == c.id)
		return role.on(q) ? Said::doing : Said::out;
	const Prober::Verdict *v = prober.judged(n, since);
	if (!v)
		return std::nullopt;
	if (v->v == Prober::GONE)
		return Said::out;
	if (v->v == Prober::UNSETTLED)
		return Said::unknown;
	return !v->direct || v->role.on(q) ? Said::doing : Said::out;	// answered: what it says it is
}

// seat q's entry here is to be compared with what its members say: they are checked, unless that is
// going on, or was done lately for this entry (found)
void Membership::look(int q)
{
	if (q < 0 || q >= view.S)
		return;
	const Entry &e = view.seat[q];
	auto it = looks.find(q);
	if (it == looks.end() || !e.is(it->second.gen, it->second.by)) {
		Look fresh;
		fresh.gen = e.gen;
		fresh.by = e.by;
		it = looks.insert_or_assign(q, fresh).first;
	}
	Look &lk = it->second;
	if (lk.since || found(q))
		return;
	lk.since = c.now;
	for (int n : e.members)
		if (n != c.id)
			prober.check(n, q);
}

const Found *Membership::found(int q) const
{
	auto it = looks.find(q);
	if (it == looks.end())
		return nullptr;
	const Look &lk = it->second;
	const bool lately = lk.at && !lk.since && c.now - lk.at < c.beats(RETRY_BEATS);
	return lately && view.seat[q].is(lk.gen, lk.by) ? &lk.found : nullptr;
}

// the looks whose members have all been heard of: what they found, and what this node does about it
void Membership::looks_due()
{
	for (auto it = looks.begin(); it != looks.end();) {
		const int q = it->first;
		Look &lk = it->second;
		if (!view.seat[q].is(lk.gen, lk.by)) {	// the entry changed: whoever still sees a difference
			it = looks.erase(it);		// looks at the new one
			continue;
		}
		++it;
		if (!lk.since)
			continue;
		const Entry e = view.seat[q];
		std::vector<Said> all;
		for (int n : e.members) {
			const std::optional<Said> s = said(n, q, lk.since);
			if (!s)
				break;
			all.push_back(*s);
		}
		if (all.size() < e.members.size())
			continue;			// a check is going on
		lk.found = assess(e, all);
		lk.at = c.now;
		lk.since = 0;
		const Found &f = lk.found;
		if (f.what == Found::fix) {
			if (f.e.primary() == c.id)
				write(q, f.e, e.primary() == c.id ? "drops a copy" : "takes over");
			else
				hint(q, { f.e.primary() });
		} else if (f.what == Found::lost) {
			// its candidates told: once, and again if it is still lost when every turn has passed
			if (!lk.told || c.now - lk.told > c.beats(CLAIM_BEATS + CLAIM_TURNS * CLAIM_STEP_BEATS)) {
				lk.told = c.now;
				c.logf("%s: no member is doing it: lost", view.describe(q).c_str());
				hint(q, candidates(q));
			}
			lost(q);
		}
	}
}

// those nodes are to look at seat q: they are sent its entry as it is here
void Membership::hint(int q, const std::vector<int> &to)
{
	Msg h = c.msg(MSG_LOOK);
	h.data = pack_entry(q, view.seat[q]);
	for (int n : to)
		if (n != c.id)
			c.send(n, Msg(h));
}

// a hint: the entry it is about is taken if greater; if it is the one here now, a node doing the seat
// looks at it at once, another keeps a claim for it (it looks at its turn, if it is a candidate)
void Membership::hinted(const Msg &m)
{
	int q;
	Entry e;
	if (!unpack_entry(m.data.data(), m.data.size(), q, e) || q < 0 || q >= view.S)
		return;
	apply_view(q, e);
	if (!view.seat[q].is(e.gen, e.by))
		return;
	if (role.on(q))
		look(q);
	else
		lost(q);
}

// a member's own seat: a copy hears nothing of its primary, a primary of a copy (dropping one is not
// urgent): the seat is looked at
void Membership::watch_seat()
{
	const int q = role.held();
	if (q < 0)
		return;
	const Entry &e = view.seat[q];
	bool quiet = false;
	if (role.kind == Role::primary) {
		for (int n : e.members)
			quiet = quiet || (n != c.id && prober.quiet(n, c.beats(DROP_BEATS)));
	} else
		quiet = e.primary() != c.id && e.primary() >= 0 && prober.quiet(e.primary(), c.beats(SUSPECT_BEATS));
	if (quiet)
		look(q);
}

// the seats nobody waits on (the design notes, section 2.2): a node that is not a primary
// looks at the seats it stores every STORED_BEATS (when it started depends on its number, so that the
// nodes storing a seat do not all look at once); after a mass loss the seats behind the first one
// lost are found too, all at once, not one after another as the requests reach them
void Membership::watch_stored()
{
	if (role.kind == Role::primary)
		return;
	const uint64_t period = c.beats(STORED_BEATS);
	if (!last_stored)
		last_stored = c.started + (uint64_t)c.id * c.lay.beat_ns() % period;
	if (c.now - last_stored < period)
		return;
	last_stored = c.now;
	for (int q : view.stores[c.id])
		if (q != role.held())
			look(q);
}
