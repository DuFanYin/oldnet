// A node's record, told and taken (R1, R5), the anti-entropy of the directory, and the node's side of an
// assignment (R9).
//
// The record is written by its node alone: the shard it is on, whether it is ready, a version that
// grows with every change of either (and with a restart), and for each request its attempt, the
// last step done and whether its state is usable. Every definition of the model is a function of
// records; there is nothing else to agree on. What a node has of the others' records is its
// directory (directory.h): whom to ask and whom to tell, and whom a dead end waits for (a node it does
// not have on a stage that can have the value is not waited for).
#include <algorithm>

#include "protocol/node.h"

// with_stores (a client's poll answered): the shards its storage holds, and its checkpoints of the poll's request (C2);
// about: the nodes the poll asked of, what this node has of each (HeardOf; at most 64)
Record NodeProtocol::record(bool with_stores, uint32_t req_id, const std::vector<int> &about) const
{
	Record r;
	r.shard = shard;
	r.ready = ready;
	r.version = record_version;
	r.counter = counter;
	if (with_stores) {
		r.stores.assign(stores.begin(), stores.end());
		r.checkpoints = checkpoints_said(req_id);
	}
	for (const auto &[k, c] : requests)
		if (!c.over)
			r.requests.push_back(Said{ k, c.attempt, c.state.held ? c.state.done : NO_STATE, said_usable(c),
						   c.state.held && has_input(c, c.state.done + 1), fetching(c), c.lag.on && !c.lag.caught });
	auto rq = requests.find(req_id);
	for (int x : about) {
		if (x < 0 || x >= lay.N || x == id || r.heard.size() >= 64)
			continue;
		const DirectoryEntry &e = directory[x];
		HeardOf h;
		h.node = x;
		const bool knows = e.contact.heard && now >= e.contact.heard && !(stalled && now - stalled <= ms_ns(set.gone_ms));
		h.ago_ms = knows ? (int32_t)std::min<uint64_t>((now - e.contact.heard) / 1000000, INT32_MAX) : -1;
		h.shard = e.shard;
		h.ready = e.ready;
		h.version = e.version;
		h.counter = e.counter;
		if (rq != requests.end()) {
			auto p = rq->second.heard.peers.find(x);
			if (p != rq->second.heard.peers.end()) {
				h.has_said = true;
				h.said = Said{ req_id, p->second.attempt, p->second.done, p->second.usable, p->second.has_input,
					       p->second.getting };
			}
		}
		r.heard.push_back(h);
	}
	return r;
}

void NodeProtocol::tell(uint16_t why, const std::vector<int> &whom, uint32_t echo, uint32_t req_id, const std::vector<int> &about)
{
	counter++;
	Msg m = msg(K_RECORD);
	m.h.flags = why;
	m.h.step = echo;
	m.data = pack_record(record(why == REC_POLL, req_id, about));
	for (int n : whom)
		if (why == REC_POLL)
			answer(n, Msg(m), false);
		else
			to(n, Msg(m), false);
}

// Anti-entropy of the directory: every poll period a node tells one node picked at random a digest of the
// versions of the records it has, a number by group of DIGEST_GROUP nodes (REC_DIGEST). For the groups whose
// digests differ, the other answers with its versions of them (REC_VERSIONS); then the two send each other
// the records the other lacks (REC_OF). Every answer is at most a datagram: what does not fit goes at a
// later exchange (the digests still differ).

namespace {

uint64_t mix(uint64_t z)	// splitmix64's
{
	z += 0x9e3779b97f4a7c15ULL;
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

} // namespace

// A sum, not an exclusive or: versions have a structure (an incarnation and a count of changes), which an
// exclusive or of them would cancel in patterns
uint64_t NodeProtocol::digest(int g) const
{
	uint64_t d = 0;
	for (int x = g * DIGEST_GROUP; x < std::min(lay.N, (g + 1) * DIGEST_GROUP); x++)
		d += mix(mix((uint64_t)x) ^ version_of(x));
	return d;
}

std::vector<char> NodeProtocol::versions(const std::vector<int> &gs) const
{
	Writer w;
	w.put<int32_t>((int32_t)gs.size());
	for (int g : gs) {
		w.put<int32_t>(g);
		for (int x = g * DIGEST_GROUP; x < std::min(lay.N, (g + 1) * DIGEST_GROUP); x++)
			w.put<uint64_t>(version_of(x));
	}
	return std::move(w.d);
}

void NodeProtocol::versions_due()
{
	if (lay.N < 2)
		return;
	rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
	int n = (int)((rng >> 33) % (uint64_t)(lay.N - 1));
	n += n >= id;
	Msg m = msg(K_RECORD);
	m.h.flags = REC_DIGEST;
	Writer w;
	for (int g = 0; g < groups(); g++)
		w.put<uint64_t>(digest(g));
	m.data = std::move(w.d);
	to(n, std::move(m), false);
}

// the groups of gs that one datagram's REC_VERSIONS holds, from the k-th on (so that, when more differ than
// fit, the next answer starts elsewhere)
static std::vector<int> fitting(const std::vector<int> &gs, size_t k, int datagram_max)
{
	const size_t per = 4 + (size_t)DIGEST_GROUP * 8;
	std::vector<int> out;
	for (size_t i = 0; i < gs.size(); i++)
		if (out.empty() || 4 + (out.size() + 1) * per <= (size_t)datagram_max)
			out.push_back(gs[(k + i) % gs.size()]);
	return out;
}

// Told another node's digest: this node's versions of the groups whose digests differ go back
void NodeProtocol::digest_msg(const Msg &m)
{
	Reader r(m.data);
	std::vector<int> differ;
	for (int g = 0; g < groups(); g++) {
		const uint64_t theirs = r.get<uint64_t>();
		if (!r.ok)
			return;
		if (theirs != digest(g))
			differ.push_back(g);
	}
	if (differ.empty())
		return;
	Msg a = msg(K_RECORD);
	a.h.flags = REC_VERSIONS;
	a.data = versions(fitting(differ, digest_turn++, link.datagram_max));
	to(m.h.src, std::move(a), false);
}

// Told the versions another node has of some groups: the records of them this node has newer go back to it
// (REC_OF, as many as a datagram holds); of the groups where it has some newer, this node's versions go back
// too (REC_VERSIONS2), unless they were themselves an answer.
void NodeProtocol::versions_msg(const Msg &m)
{
	Reader r(m.data);
	Writer w;
	int k = 0;
	std::vector<int> older;
	uint64_t seen = 0;
	w.put<int32_t>(0);
	const int32_t n = r.get<int32_t>();
	for (int i = 0; i < n && r.ok; i++) {
		const int32_t g = r.get<int32_t>();
		if (!r.ok || g < 0 || g >= groups())
			return;
		bool newer = false;
		for (int x = g * DIGEST_GROUP; x < std::min(lay.N, (g + 1) * DIGEST_GROUP); x++) {
			const uint64_t theirs = r.get<uint64_t>(), mine = version_of(x);
			if (!r.ok)
				return;
			if (x == id && theirs > mine)	// a record of an earlier life of this node
				seen = std::max(seen, theirs);
			newer = newer || theirs > mine;
			if (mine <= theirs || w.d.size() + 20 > (size_t)link.datagram_max)
				continue;
			w.put<int32_t>(x);
			w.put<int32_t>(x == id ? shard : directory[x].shard);
			w.put<uint32_t>(x == id ? ready : directory[x].ready);
			w.put<uint64_t>(mine);
			k++;
		}
		if (newer)
			older.push_back(g);
	}
	if (seen)
		learnt_self(seen);
	if (k) {
		memcpy(w.d.data(), &k, 4);
		Msg a = msg(K_RECORD);
		a.h.flags = REC_OF;
		a.data = std::move(w.d);
		to(m.h.src, std::move(a), false);
	}
	if (!older.empty() && m.h.flags == REC_VERSIONS) {
		Msg a = msg(K_RECORD);
		a.h.flags = REC_VERSIONS2;
		a.data = versions(fitting(older, 0, link.datagram_max));
		to(m.h.src, std::move(a), false);
	}
}

// Node x became ready on shard q (REC_READY). It is told this node's record, and the records this node has of
// the nodes on q's neighbouring shards, as many as a datagram holds (REC_OF, step 1): within a round trip, not
// a poll period, it knows its neighbours (who pushes, how far each is), and tells its record to those it did
// not know (records_of_msg), which then push to it
void NodeProtocol::ready_answer(int x, int32_t q)
{
	tell(REC_PERIODIC, { x });
	if (q < 0 || q >= lay.S)
		return;
	Writer w;
	w.put<int32_t>(0);
	int k = 0;
	for (int y : directory.neighbours(q)) {
		if (y == x || !directory[y].version || !directory[y].ready)
			continue;
		if (w.d.size() + 20 > (size_t)link.datagram_max)
			break;
		w.put<int32_t>(y);
		w.put<int32_t>(directory[y].shard);
		w.put<uint32_t>(directory[y].ready);
		w.put<uint64_t>(directory[y].version);
		k++;
	}
	if (!k)
		return;
	memcpy(w.d.data(), &k, 4);
	Msg a = msg(K_RECORD);
	a.h.flags = REC_OF;
	a.h.step = 1;
	a.data = std::move(w.d);
	to(x, std::move(a), false);
}

// other nodes' records passed on, unchanged; the newer version counts. In answer to this node's REC_READY
// (step 1): those it did not have on its neighbouring shards are told its record
void NodeProtocol::records_of_msg(const Msg &m)
{
	Reader r(m.data);
	const int32_t k = r.get<int32_t>();
	uint64_t seen = 0;
	for (int i = 0; i < k && r.left >= 20; i++) {
		const int32_t x = r.get<int32_t>(), s = r.get<int32_t>();
		const bool rd = r.get<uint32_t>() != 0;
		const uint64_t v = r.get<uint64_t>();
		if (x != id) {
			const bool fresh = directory[x].version == 0;
			learn(x, s, rd, v);
			if (fresh && m.h.step == 1 && ready && rd && s >= 0 && s < lay.S) {
				const std::vector<int> nb = directory.neighbours(shard);
				if (std::find(nb.begin(), nb.end(), x) != nb.end())
					tell(REC_PERIODIC, { x });
			}
			continue;
		}
		// this node's own record, as another node has it: of an earlier life of this node when newer
		// than its own, or of its version but not the same (another shard or readiness, or told more times
		// than this life has told it)
		const uint64_t told = m.h.attempt;	// in answer to an older record: its counter + 1
		if (v > record_version || (v == record_version && (s != shard || rd != ready || (told && told - 1 > counter))))
			seen = std::max(seen, v);
	}
	if (seen)
		learnt_self(seen);
}

// A node whose record here is newer than the one it told, or of its version but not the same, is told the
// one here (REC_OF, with its counter), once a poll period at most
void NodeProtocol::older_record(int src)
{
	const DirectoryEntry &e = directory[src];
	if (!e.version || (told_older[src] && now - told_older[src] < ms_ns(set.poll_ms)))
		return;
	told_older[src] = now;
	counts.told_older++;
	Writer w;
	w.put<int32_t>(1);
	w.put<int32_t>(src);
	w.put<int32_t>(e.shard);
	w.put<uint32_t>(e.ready);
	w.put<uint64_t>(e.version);
	Msg a = msg(K_RECORD);
	a.h.flags = REC_OF;
	a.h.attempt = (uint64_t)e.counter + 1;
	a.data = std::move(w.d);
	to(src, std::move(a), false);
}

// Another node has a record of this node newer than its own, or of its version and not the same: of an
// earlier life of it (its incarnation is kept in its storage, which was wiped since). Its records would not
// be taken; it takes the incarnation after that one, keeps it in its storage and tells its neighbours.
void NodeProtocol::learnt_self(uint64_t seen)
{
	const uint32_t was = incarnation;
	incarnation = (uint32_t)(seen >> 32) + 1;
	record_version = (uint64_t)incarnation << 32;
	counts.incarnations_learnt++;
	logf("a record of an earlier life of this node is newer than its own (its storage was wiped): incarnation %u, not %u",
	     incarnation, was);
	store.incarnation_kept(incarnation);
	tell(REC_PERIODIC, directory.neighbours(shard));
}

// Node x's record into the directory. A newer version means the node has since moved, restarted or
// loaded its shard: it holds no state of the time of its last record, and what that record said of its
// progress, on the shard it was on, no longer counts.
void NodeProtocol::learn(int x, int32_t shard_, bool ready_, uint64_t version)
{
	if (directory.learn(x, shard_, ready_, version))
		for (auto &[k, c] : requests)
			c.heard.peers.erase(x);
}

void NodeProtocol::record_msg(const Msg &m)
{
	const int src = m.h.src;
	if (src >= lay.N)
		return;
	if (m.h.flags == REC_DIGEST) {
		digest_msg(m);
		return;
	}
	if (m.h.flags == REC_VERSIONS || m.h.flags == REC_VERSIONS2) {
		versions_msg(m);
		return;
	}
	if (m.h.flags == REC_OF) {
		records_of_msg(m);
		return;
	}
	Record rec;
	std::vector<Name> names;
	if (!unpack_record(m.data, rec, names))
		return;
	learn(src, rec.shard, rec.ready, rec.version);
	// a record older than the one here, or of its version but not the same, is not taken. One of its
	// version but not the same is of an earlier life of the node, whose storage was wiped since and its
	// incarnation with it; an older one or one told no more times may be too, or may be one told late or
	// twice in this life, which comes among ones taken. The node is told what is here, so that it learns
	// that its records are taken for old: for one not the same, or when nothing of it was taken for a poll
	// period (all an earlier life's are refused)
	const DirectoryEntry &e = directory[src];
	const bool other = rec.version == e.version && (rec.shard != e.shard || rec.ready != e.ready);
	if (other || !directory.told(src, rec.version, rec.counter)) {	// an older telling of it
		if (other || !taken_from[src] || now - taken_from[src] >= ms_ns(set.poll_ms))
			older_record(src);
		return;
	}
	taken_from[src] = now;
	if (m.h.flags == REC_READY)
		ready_answer(src, rec.shard);
	for (const Said &s : rec.requests) {
		auto it = requests.find(s.req_id);
		if (it == requests.end())		// a record does not start a request here: its values and
			continue;		// its client's polls do
		RequestState &c = it->second;
		if (s.attempt > c.attempt)
			new_attempt(c, s.attempt);
		c.heard.peers[src] = Peer{ s.attempt, s.done, s.usable, s.has_input, s.getting, now, usable(c) ? c.state.done : NO_STATE, s.catching };
		// R4: a node that had not the value answered with its record and what its "no" means: it
		// makes such values and is beyond this one (it says so itself, name by name), or has no
		// usable state, or neither (it has not got there, or it only takes the value as input too).
		// A node that has it and does not give it now says so: it has it (the pieces are pulled from one
		// node that has it), or it is on its way from it.
		if (m.h.flags != REC_NO || m.h.req_id != s.req_id || s.attempt != c.attempt)
			continue;
		if (auto p = c.wait.pulled_at.find(src); p != c.wait.pulled_at.end()) {
			c.wait.answered_in[src] = now - std::min(now, p->second);
			c.wait.pulled_at.erase(p);
		}
		RequestState::Wait::Asked &asked = c.wait.asked[src];
		asked.answered = now;
		asked.unanswered = 0;
		for (Name n : names) {
			const uint8_t bits = n.kind;
			n.kind &= (uint8_t)~(NAME_BEYOND | NAME_HAVE | NAME_COMING);
			// a checkpoint or a whole state coming in pieces is pulled by piece when not waited for too
			// (checkpoints.cpp)
			if (std::find(c.wait.block.begin(), c.wait.block.end(), n) == c.wait.block.end() &&
			    !((n.kind == V_CHECKPOINT || n.kind == V_STATE) && c.kept.coming.count(n)))
				continue;
			Answer a = NOT_YET;
			if (bits & NAME_COMING) {	// aux: 1 + the milliseconds it is on its way from there at most
				a = COMING;
				const uint64_t t = now + (uint64_t)std::max(m.h.aux - 1, 0) * 1000000 + ms_ns(set.quiet_ms);
				uint64_t &until = c.wait.coming_until[n];
				until = std::max(until, t);
				// D3: of what comes in pieces from that node, the pieces asked wait on its link up (checkpoints.cpp)
				if (n.kind == V_CHECKPOINT || n.kind == V_STATE)
					if (auto k = c.kept.coming.find(n); k != c.kept.coming.end() && !k->second.from.empty() &&
									    k->second.from.begin()->first == src)
						k->second.asked.told = std::max(k->second.asked.told, t);
			}
			else if (bits & NAME_HAVE) {
				a = HAS;
				if (via < 0)
					c.wait.said_has[n].insert(src);
			}
			else if (makes(rec.shard, n))
				a = !s.usable ? NO_HOPE : (bits & NAME_BEYOND) ? PASSED : NOT_YET;
			auto [w, fresh] = c.wait.no[n].try_emplace(src, a);
			if (fresh || w->second != a) {	// a checkpoint's holder that has not: the next asked at once (checkpoint_asked)
				w->second = a;
				c.wait.t_no = now;
			}
		}
		// a value waited for that a node says it has, and every answer to this node's pulls in: its pieces are pulled
		// now (pull_pieces), not at the next tick. Not before: one may say that it is on its way (its push), and a copy
		// pulled meanwhile would come twice. Nor when the nodes that push it here have all passed it (sender_passed, a
		// pusher's HAS among the evidence): none of it is on its way, whatever the others answer (a node gone never
		// does). An answer missing otherwise (lost, or its node gone): at the tick, as before
		bool has = false, passed_all = false;
		for (const Name &n : c.wait.block) {
			auto no = c.wait.no.find(n);
			if (no == c.wait.no.end() || std::none_of(no->second.begin(), no->second.end(), [](const auto &a) { return a.second == HAS; }))
				continue;
			has = true;
			passed_all = passed_all || sender_passed(c, pulled_as(c, n)) >= 0;
		}
		if (has && (c.wait.pulled_at.empty() || passed_all))
			pull_pieces(c);
	}
}

// R9, the node's side. An assignment carries the version of this node's record its client saw,
// and for each request the node that stays on the shard this node leaves, with how far that
// node's record said its state is. Not taken: the record has changed since; or this node holds a
// usable state of some request and the node named for it is not farther on than this node is
// now (farther, msg.h). A state farther on along the same chain is all that this one could become,
// so nothing is lost by leaving; and since every node that leaves names one that is farther on in
// this one order, the farthest of a shard never leaves, whatever several clients believe at the
// same time.
void NodeProtocol::assign_msg(const Msg &m)
{
	const int q = m.h.to;
	if (q < 0 || q >= lay.S || q == shard)
		return;
	std::vector<Keep> keep;
	unpack_keep(m.data, keep);
	if (set.guard) {
		bool no = m.h.attempt != record_version;
		for (const auto &[k, c] : requests) {
			if (!usable(c))
				continue;
			bool stays = false;
			const Keep here{ k, id, c.attempt, c.state.done };
			for (const Keep &kp : keep)
				if (kp.req_id == k && kp.node >= 0 && kp.node != id)
					stays = stays || farther(kp, here, set.keep_far);
			no = no || !stays;
		}
		if (no) {
			counts.refused++;
			Msg a = msg(K_RECORD);
			a.h.flags = REC_REFUSE;
			a.h.to = q;
			counter++;
			a.data = pack_record(record(true, m.h.req_id));	// as a poll's answer (the client takes it as one)
			answer(m.h.src, std::move(a), false);
			return;
		}
	}
	counts.moves++;
	logf("assigned to shard %d (was on %d) by %d", q, shard, m.h.src);
	move_to(q, stores.count(q) ? -1 : m.h.pos);
}

// to another shard: every state goes; the checkpoints it holds stay (C4: holders_give; without it those of the
// shard left go unless the node stores it by the layout: it is no longer a giver of it), their copies still to
// push go to none (C1: it is no longer its shard's pusher); the new record is told to the old neighbours too
void NodeProtocol::move_to(int q, int from)
{
	std::vector<int> whom = directory.neighbours(shard);
	for (auto &[k, c] : requests) {
		drop_state(c, true);
		c.checkpoints.push = c.checkpoints.out = NO_STATE;
		c.checkpoints.push_left.clear();
		for (const auto &p : c.checkpoints.copies)	// they go on as answers to pulls, if asked
			up.push_ended({ c.id, Name{ V_CHECKPOINT, 0, shard, p.step }, p.to });
		c.checkpoints.copies.clear();
	}
	if (!set.holders_give && shard != q && !lay.gives_checkpoint(id, q, shard))
		drop_shard_checkpoints(shard);
	shard = q;
	ready = false;
	record_version++;
	load_epoch++;
	load_again.reset();
	cmp.load(q, from, load_epoch);
	for (int n : directory.neighbours(shard))
		if (std::find(whom.begin(), whom.end(), n) == whom.end())
			whom.push_back(n);
	tell(REC_PERIODIC, whom);
}

void NodeProtocol::loaded(uint64_t t, uint32_t load_epoch_, bool ok)
{
	now = t;
	if (load_epoch_ != load_epoch)
		return;
	if (!ok) {		// the shard could not be fetched, or (loaded) cannot be computed here: back to the home
				// shard (R1); the client, seeing the shard empty, assigns again. The home shard itself:
				// loaded again after a while (no client assigns a node to the shard it is on)
		logf("could not load shard %d%s", shard, ready ? " (it cannot be computed here)" : "");
		if (shard != lay.home(id) && stores.count(lay.home(id)))
			move_to(lay.home(id), -1);
		else if (shard == lay.home(id) && !ready)
			load_again = now + ms_ns(set.load_retry_ms);
		return;
	}
	ready = true;
	record_version++;
	logf("ready on shard %d", shard);
	tell(REC_READY, directory.neighbours(shard));	// and their records back at once
}

void NodeProtocol::stored(uint64_t t, int shard_)
{
	now = t;
	stores.insert(shard_);
}
