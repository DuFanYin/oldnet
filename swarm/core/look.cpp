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
// STORED_BEATS; a candidate, when its claim is due; a node given a hint. All of these are hints in the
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
	return !v->direct || v->said.role.on(q) ? Said::doing : Said::out;	// answered: what it says it is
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
		const uint64_t since = lk.since;
		lk.found = assess(e, all);
		lk.at = c.now;
		lk.since = 0;
		const Found f = lk.found;
		if (role.kind == Role::primary && role.q == q && e.primary() != c.id &&
		    !(f.what == Found::fix && f.e.primary() == c.id)) {
			settle(q, e, f, since);		// two primaries of this node's seat
			continue;
		}
		if (f.what == Found::fix) {
			if (f.e.primary() == c.id)
				write(q, f.e, e.primary() == c.id ? "drops a copy" : "takes over");
			else
				hint(q, { f.e.primary() });
		} else if (f.what == Found::lost) {
			// its candidates told: once, and again at a rate while it is found lost; not by a
			// candidate looking for its claim (it was told: whoever told it told them all)
			auto cl = claims.find(q);
			const bool was_told = cl != claims.end() && e.is(cl->second.gen, cl->second.by);
			if (!was_told && (!lk.told || c.now - lk.told > c.beats(TELL_BEATS))) {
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
// looks at it at once, another keeps a claim for it (it looks when the claim is due, if it is a candidate)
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

// Two primaries of one seat: this node is doing seat q as its primary, and entry e, greater than the
// one it was primary by, names another; f is what a look at e found (its members asked since
// `since`). The one with more of the seat's state keeps it, as each says itself:
//   - no member of e is doing the seat; or its first member doing it says it is not the primary yet
//     (it is reading its share, or is a copy that would take over), or has less of the sequences'
//     state than this node (Data::compare): this node writes itself in again above e, and keeps the
//     seat. Its sources are asked for what went elsewhere meanwhile.
//   - it says it is the primary and is not behind, or it is reached through witnesses only (it cannot
//     be asked: the order of the entries decides): this node steps down.
//   - it cannot be told (this node may be the one cut off): looked at again (watch_seat).
// The other node, seeing this node's entry above its own, finds the same answer from its side: the
// comparison is of the same two states. Writing back takes the other's own word, so two nodes that
// cannot reach each other never write over each other on this rule.
void Membership::settle(int q, const Entry &e, const Found &f, uint64_t since)
{
	if (f.what == Found::wait)
		return;
	const int w = f.what == Found::same ? e.primary() : f.what == Found::fix ? f.e.primary() : -1;
	const Prober::Verdict *v = w >= 0 ? prober.judged(w, since) : nullptr;
	if (v && v->direct && v->said.q != q)
		return;				// it was asked about another seat: looked at again
	const char *why = nullptr;
	if (w < 0)
		why = "no member of it is doing the seat";
	else if (v && v->direct && !(v->said.role == Role{ Role::primary, q }))
		why = "its primary is not ready";
	else if (v && v->direct && c.d.compare(v->said.state) > 0)
		why = "its primary has less of the sequences' state";
	if (why) {
		c.logf("%s: %s: this node keeps the seat", view.describe(q).c_str(), why);
		Entry ne;
		ne.members = { c.id };
		write(q, ne, "keeps its seat");
		c.d.seat_kept();
		return;
	}
	c.logf("%s: node %d has the seat%s: this node steps down", view.describe(q).c_str(), w,
	       v && v->direct ? "" : " (it cannot be asked itself)");
	set_role(e.has(c.id) ? Role{ Role::copy, q } : Role{ Role::idle, -1 });	// a copy: the state stays
}

// Data's question, of a primary whose sequence cannot go on from its state: the steps it lacks went to
// node n, as the seat before says. Has n the seat's state? Asked itself (a check with this node's
// seat: on the way it is told this node's entry of the seat, and what this node has): it says it is
// doing the seat as its primary, with more of the sequences' state than this node: 1 (it finds this
// node's entry, writes itself in above it, and this node steps down: Membership::settle). It is gone,
// does something else, is not ahead, or is reached through witnesses only: -1 (the state is nowhere:
// the sequence is computed again). Being asked: 0. Asked again every RETRY_BEATS while Data asks.
int Membership::rival(int n)
{
	if (role.kind != Role::primary || n < 0 || n >= c.lay.N || n == c.id)
		return -1;
	auto &a = asked_rival;
	if (a.node != n) {
		a.node = n;
		a.since = 0;
	}
	if (!a.since) {
		a.since = c.now;
		prober.check(n, role.q);
	}
	const Prober::Verdict *v = prober.judged(n, a.since);
	if (!v)
		return 0;
	if (v->direct && v->said.q != role.q) {	// a check about another seat was going on: asked again
		a.since = 0;
		return 0;
	}
	if (c.now - v->at >= c.beats(RETRY_BEATS))
		a.since = 0;
	return v->v == Prober::THERE && v->direct && v->said.role == Role{ Role::primary, role.q } &&
			       c.d.compare(v->said.state) < 0
		       ? 1
		       : -1;
}

// a member's own seat: a copy hears nothing of its primary, a primary of a copy (dropping one is not
// urgent): the seat is looked at; and a primary whose seat's entry names another, until the two are
// settled
void Membership::watch_seat()
{
	const int q = role.held();
	if (q < 0)
		return;
	const Entry &e = view.seat[q];
	bool quiet = false;
	if (role.kind == Role::primary && e.primary() != c.id)
		quiet = true;
	else if (role.kind == Role::primary) {
		for (int n : e.members)
			quiet = quiet || (n != c.id && prober.quiet(n, c.beats(DROP_BEATS)));
	} else
		quiet = e.primary() != c.id && e.primary() >= 0 && prober.quiet(e.primary(), c.beats(SUSPECT_BEATS));
	if (quiet)
		look(q);
}

// the seats nobody waits on (the design notes, section 2.2): a node looks at the seats it
// stores every STORED_BEATS (when it started depends on its number, so that the nodes storing a seat
// do not all look at once); after a mass loss the seats behind the first one lost are found too, all
// at once, not one after another as the requests reach them. Whatever it does: a seat can be claimed
// only while a node storing its share is left, and after a mass loss most nodes left are primaries.
void Membership::watch_stored()
{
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
