// A node's record and the directory (R1, R5), and the node's side of an assignment (R9).
//
// The record is written by its node alone: the seat it is on, whether it is ready, a version that
// grows with every change of either (and with a restart), and for each conversation its round, the
// last step done and whether its state is usable. Every definition of the model is a function of
// records; there is nothing else to agree on. What a node has of the others' records is its
// directory, used only to decide whom to ask and whom to tell.
#include <algorithm>

#include "swarm/core/core.h"

Record Core::record(bool with_stores) const
{
	Record r;
	r.seat = seat;
	r.ready = ready;
	r.ver = ver;
	r.counter = counter;
	if (with_stores) {
		r.stores.assign(stores.begin(), stores.end());
		for (const auto &[k, m] : saves)
			for (const auto &[qs, t] : m)
				r.saves.push_back(SaveSaid{ k, qs.first, qs.second });
	}
	for (const auto &[k, c] : convs)
		r.convs.push_back(Said{ k, c.round, c.has_state ? c.done : NO_STATE, said_usable(c) });
	return r;
}

void Core::tell(uint16_t why, const std::vector<int> &whom, uint32_t echo)
{
	counter++;
	Msg m = msg(K_RECORD);
	m.h.flags = why;
	m.h.step = echo;
	m.data = pack_record(record(why == REC_POLL));
	for (int n : whom)
		if (why == REC_POLL)
			answer(n, Msg(m), false);
		else
			to(n, Msg(m), false);
}

std::vector<int> Core::group_holders(int g) const
{
	std::vector<int> out;
	for (int n = 0; n < lay.N; n++)
		if (n != id && dir[n].seat >= 0 && lay.group(dir[n].seat) == g && dir[n].ready)
			out.push_back(n);
	return out;
}

std::vector<int> Core::holders(int q) const
{
	std::vector<int> out;
	for (int n = 0; n < lay.N; n++)
		if (n != id && dir[n].seat == q && dir[n].ready)
			out.push_back(n);
	return out;
}

// The neighbours of seat q: the nodes on the seats it exchanges values with, its group's and the
// same rank's of the groups before and after (the last group and group 0 are adjacent). Those the
// directory has there, and those whose home is there (how an empty directory starts).
std::vector<int> Core::neighbours(int q) const
{
	const int g = lay.group(q), k = lay.rank(q);
	auto near = [&](int s) { return s >= 0 && (lay.group(s) == g || s == lay.seat(g + 1, k) || s == lay.seat(g - 1, k)); };
	std::vector<int> out;
	for (int n = 0; n < lay.N; n++)
		if (n != id && (near(dir[n].seat) || near(lay.home(n))))
			out.push_back(n);
	return out;
}

void Core::learn(int n, int32_t seat_, bool ready_, uint32_t ver_)
{
	if (n < 0 || n >= lay.N || n == id || ver_ <= dir[n].ver)
		return;
	dir[n].seat = seat_;
	dir[n].ready = ready_;
	dir[n].ver = ver_;
	dir[n].counter = 0;
}

// Anti-entropy of the directory: every ask period a node tells one node picked at random the
// versions of the records it has; the two send each other the records the other lacks.
void Core::versions_due()
{
	if (lay.N < 2)
		return;
	rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
	int n = (int)((rng >> 33) % (uint64_t)(lay.N - 1));
	n += n >= id;
	Msg m = msg(K_RECORD);
	m.h.flags = REC_VERSIONS;
	Writer w;
	for (int x = 0; x < lay.N; x++)
		w.put<uint32_t>(x == id ? ver : dir[x].ver);
	m.data = std::move(w.d);
	to(n, std::move(m), false);
}

void Core::record_msg(const Msg &m)
{
	const int src = m.h.src;
	if (src >= lay.N)
		return;
	if (m.h.flags == REC_VERSIONS || m.h.flags == REC_VERSIONS2) {
		Reader r(m.data);
		Writer w;
		int k = 0;
		bool older = false;
		w.put<int32_t>(0);
		for (int x = 0; x < lay.N && r.left >= 4; x++) {
			const uint32_t theirs = r.get<uint32_t>(), mine = x == id ? ver : dir[x].ver;
			older = older || theirs > mine;
			if (mine <= theirs)
				continue;
			w.put<int32_t>(x);
			w.put<int32_t>(x == id ? seat : dir[x].seat);
			w.put<uint32_t>(x == id ? ready : dir[x].ready);
			w.put<uint32_t>(mine);
			k++;
		}
		if (k) {
			memcpy(w.d.data(), &k, 4);
			Msg a = msg(K_RECORD);
			a.h.flags = REC_OF;
			a.data = std::move(w.d);
			to(src, std::move(a), false);
		}
		if (older && m.h.flags == REC_VERSIONS) {
			Msg a = msg(K_RECORD);
			a.h.flags = REC_VERSIONS2;
			Writer v;
			for (int x = 0; x < lay.N; x++)
				v.put<uint32_t>(x == id ? ver : dir[x].ver);
			a.data = std::move(v.d);
			to(src, std::move(a), false);
		}
		return;
	}
	if (m.h.flags == REC_OF) {	// other nodes' records passed on, unchanged; the newer version counts
		Reader r(m.data);
		const int32_t k = r.get<int32_t>();
		for (int i = 0; i < k && r.left >= 16; i++) {
			const int32_t x = r.get<int32_t>(), s = r.get<int32_t>();
			const bool rd = r.get<uint32_t>() != 0;
			learn(x, s, rd, r.get<uint32_t>());
		}
		return;
	}
	Record rec;
	std::vector<Name> names;
	if (!unpack_record(m.data, rec, names))
		return;
	learn(src, rec.seat, rec.ready, rec.ver);
	Dir &d = dir[src];
	if (rec.ver != d.ver || rec.counter <= d.counter)	// an older telling of it
		return;
	d.counter = rec.counter;
	for (const Said &s : rec.convs) {
		auto it = convs.find(s.conv);
		if (it == convs.end())		// a record does not start a conversation here: its values and
			continue;		// its client's asking do
		Conv &c = it->second;
		if (s.round > c.round)
			new_round(c, s.round);
		c.peers[src] = Peer{ s.round, s.done, s.usable };
		// R4: a node that had not the value answered with its record and what its "no" means: it
		// makes such values and is beyond this one (it says so itself, name by name), or has no
		// usable state, or neither (it has not got there, or it only takes the value as input too).
		if (m.h.flags == REC_NO && m.h.seq == s.conv && s.round == c.round)
			for (Name n : names) {
				const bool is_beyond = n.kind & NAME_BEYOND;
				n.kind &= (uint8_t)~NAME_BEYOND;
				if (std::find(c.block.begin(), c.block.end(), n) == c.block.end())
					continue;
				Answer a = NOT_YET;
				if (makes(rec.seat, n))
					a = !s.usable ? NO_HOPE : is_beyond ? PASSED : NOT_YET;
				c.no[n][src] = a;
			}
	}
}

// R9, the node's side. An assignment carries the version of this node's record its client saw,
// and for each conversation the node that stays on the seat this node leaves, with how far that
// node's record said its state is. Not taken: the record has changed since; or this node holds a
// usable state of some conversation and the node named for it is not farther on than this node is
// now (a later round; in the same round more steps done; as many and a lower number). A state
// farther on along the same chain is all that this one could become, so nothing is lost by
// leaving; and since every node that leaves names one that is farther on in this one order, the
// farthest of a seat never leaves, whatever several clients believe at the same time.
void Core::assign_msg(const Msg &m)
{
	const int q = m.h.to;
	if (q < 0 || q >= lay.S || q == seat)
		return;
	std::vector<Keep> keep;
	unpack_keep(m.data, keep);
	if (set.guard) {
		bool no = m.h.gen != ver;
		for (const auto &[k, c] : convs) {
			if (!usable(c))
				continue;
			bool stays = false;
			for (const Keep &kp : keep) {
				if (kp.conv != k || kp.node < 0 || kp.node == id)
					continue;
				if (!set.keep_far)
					stays = stays || kp.node < id;
				else
					stays = stays || kp.round > c.round ||
						(kp.round == c.round && (kp.done > c.done || (kp.done == c.done && kp.node < id)));
			}
			no = no || !stays;
		}
		if (no) {
			refused++;
			Msg a = msg(K_RECORD);
			a.h.flags = REC_REFUSE;
			a.h.to = q;
			counter++;
			a.data = pack_record(record(true));
			answer(m.h.src, std::move(a), false);
			return;
		}
	}
	moves++;
	logf("assigned to seat %d (was on %d) by %d", q, seat, m.h.src);
	move_to(q, stores.count(q) ? -1 : m.h.pos);
}

// to another seat: every state goes; the new record is told to the old neighbours too
void Core::move_to(int q, int from)
{
	std::vector<int> whom = neighbours(seat);
	for (auto &[k, c] : convs)
		drop_state(c);
	seat = q;
	ready = false;
	ver++;
	epoch++;
	cmp.load(q, from, epoch);
	for (int n : neighbours(seat))
		if (std::find(whom.begin(), whom.end(), n) == whom.end())
			whom.push_back(n);
	tell(REC_PERIODIC, whom);
}

void Core::loaded(uint64_t t, uint32_t ep, bool ok)
{
	now = t;
	if (ep != epoch)
		return;
	if (!ok) {		// the share could not be copied: back to the home seat (R1); the client,
				// seeing the seat still empty, assigns again
		logf("could not read seat %d's share", seat);
		if (seat != lay.home(id) && stores.count(lay.home(id)))
			move_to(lay.home(id), -1);
		return;
	}
	ready = true;
	ver++;
	logf("ready on seat %d", seat);
	tell(REC_PERIODIC, neighbours(seat));
}

void Core::stored(uint64_t t, int seat_)
{
	now = t;
	stores.insert(seat_);
}
