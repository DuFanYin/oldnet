// The view spreading (the design notes, section 8): two rules. Those who change an entry push
// it: to the nodes the seat concerns when they change it, and as primaries every AE_BEATS. Those who
// suspect theirs is old pull it: from the node that showed a newer one, and from the nodes storing
// the seat, which every change is told (so two nodes whose views of each other's seats are both old
// still find each other, and two writers of one seat do); a primary pulls its own seat's and its
// neighbours' every AE_BEATS.
#include <cstring>

#include "swarm/core/core.h"

// the nodes seat q's entry concerns: the members of the seats that send to it or get from it (its
// group, the seats before and after, the owner's seat for group 0 and the head), and the nodes
// storing it
std::vector<int> Membership::interest(int q) const
{
	const Layout &L = c.lay;
	std::set<int> seats;
	const int g0 = q - q % L.P;
	for (int p = g0; p < g0 + L.P; p++)
		seats.insert(p);
	if (q - L.P >= 0)
		seats.insert(q - L.P);
	if (q + L.P < L.S)
		seats.insert(q + L.P);
	if (L.group(q) == 0 || L.last_group(q))
		seats.insert(0);
	if (q == 0)
		for (int p = 0; p < L.S; p++)
			if (L.group(p) == 0 || L.last_group(p))
				seats.insert(p);
	std::set<int> out;
	for (int p : seats)
		for (int n : view.seat[p].members)
			out.insert(n);
	for (int n : view.storers(q))
		out.insert(n);
	out.erase(c.id);
	return std::vector<int>(out.begin(), out.end());
}

// a changed entry: to the nodes it concerns, its old members and its new ones
void Membership::announce(int q, const Entry &e, const std::vector<int> &also)
{
	std::set<int> to(also.begin(), also.end());
	for (int n : interest(q))
		to.insert(n);
	for (int n : e.members)
		to.insert(n);
	to.erase(c.id);
	Msg v = c.msg(MSG_VIEW);
	v.data = pack_entry(q, e);
	for (int n : to)
		c.send(n, Msg(v));
}

// seat q's entry here may be old: pulled from hint first (the node that showed a newer one), then
// from a node storing it
void Membership::stale(int q, int hint)
{
	if (q >= 0 && q < view.S)
		gossip.want.insert({ q, hint });
}

void Membership::pulls()
{
	for (int k = 0; k < 8 && !gossip.want.empty(); k++) {
		const auto [q, hint] = *gossip.want.begin();
		gossip.want.erase(gossip.want.begin());
		if (hint >= 0)
			prober.ping(hint, q);
		const std::vector<int> st = view.storers(q);
		if (!st.empty()) {
			prober.rng = prober.rng * 6364136223846793005ULL + 1442695040888963407ULL;
			const int n = st[(prober.rng >> 33) % st.size()];
			if (n != c.id && n != hint)
				prober.ping(n, q);
		}
	}
}

// a primary, every AE_BEATS: its entry pushed to the nodes its seat concerns (datagrams: one lost is
// sent again next time), and the entries of the seats it sends to pulled
void Membership::anti_entropy()
{
	if (role.kind != Role::primary || c.now - gossip.last_ae < c.beats(AE_BEATS))
		return;
	gossip.last_ae = c.now;
	const int seat = role.q;
	Msg v = c.msg(MSG_VIEW);
	v.data = pack_entry(seat, view.seat[seat]);
	v.h.bytes = v.data.size();
	for (int n : interest(seat))
		c.io.datagram(n, Msg(v));
	const Links &lk = c.lay.links[seat];
	std::set<int> to;
	const int g0 = seat - lk.rank;
	for (int p = g0; p < g0 + lk.P; p++)
		to.insert(p);
	if (lk.next >= 0)
		to.insert(lk.next);
	for (int h : lk.heads)
		to.insert(h);
	if (lk.head || c.lay.group(seat) == 0)
		to.insert(0);
	for (int q : to)	// its own seat's too: another writer of it is found through the storers
		stale(q, -1);
}

// a node that sent this node a message for a seat it does not hold: told the seat's entry (once for
// each generation)
void Membership::correct(int node, int q)
{
	if (node < 0 || node >= c.lay.N || q < 0 || q >= view.S)
		return;
	if (!gossip.told.insert({ node, ((uint64_t)q << 32) | view.seat[q].gen }).second)
		return;
	Msg v = c.msg(MSG_VIEW);
	v.data = pack_entry(q, view.seat[q]);
	c.send(node, std::move(v));
}
