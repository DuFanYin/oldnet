// A node's record, told and taken (R1, R5), the anti-entropy of the directory, and the node's side of an
// assignment (R9).
//
// The record is written by its node alone: the shard it is on, whether it is ready, a version that
// grows with every change of either (and with a restart), and for each request its attempt, the
// last step done and whether its state is usable. Every definition of the model is a function of
// records; there is nothing else to agree on. What a node has of the others' records is its
// directory (directory.h), used only to decide whom to ask and whom to tell.
#include <algorithm>

#include "protocol/node.h"

Record NodeProtocol::record(bool with_stores) const
{
	Record r;
	r.shard = shard;
	r.ready = ready;
	r.version = record_version;
	r.counter = counter;
	if (with_stores) {
		r.stores.assign(stores.begin(), stores.end());
		for (const auto &[k, m] : checkpoints)
			for (const auto &[qs, t] : m)
				r.checkpoints.push_back(CheckpointSaid{ k, qs.first, qs.second });
	}
	for (const auto &[k, c] : requests)
		r.requests.push_back(Said{ k, c.attempt, c.state.held ? c.state.done : NO_STATE, said_usable(c) });
	return r;
}

void NodeProtocol::tell(uint16_t why, const std::vector<int> &whom, uint32_t echo)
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

// Anti-entropy of the directory: every poll period a node tells one node picked at random the
// versions of the records it has; the two send each other the records the other lacks.

// the versions of the records this node has, by node: its own and its directory's
std::vector<char> NodeProtocol::versions() const
{
	Writer w;
	for (int x = 0; x < lay.N; x++)
		w.put<uint64_t>(version_of(x));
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
	m.h.flags = REC_VERSIONS;
	m.data = versions();
	to(n, std::move(m), false);
}

// Told the versions another node has: the records this node has newer go back to it (REC_OF); when it has
// some newer, this node's versions go back too (REC_VERSIONS2), unless they were themselves an answer.
void NodeProtocol::versions_msg(const Msg &m)
{
	Reader r(m.data);
	Writer w;
	int k = 0;
	bool older = false;
	w.put<int32_t>(0);
	for (int x = 0; x < lay.N && r.left >= 8; x++) {
		const uint64_t theirs = r.get<uint64_t>(), mine = version_of(x);
		older = older || theirs > mine;
		if (mine <= theirs)
			continue;
		w.put<int32_t>(x);
		w.put<int32_t>(x == id ? shard : directory[x].shard);
		w.put<uint32_t>(x == id ? ready : directory[x].ready);
		w.put<uint64_t>(mine);
		k++;
	}
	if (k) {
		memcpy(w.d.data(), &k, 4);
		Msg a = msg(K_RECORD);
		a.h.flags = REC_OF;
		a.data = std::move(w.d);
		to(m.h.src, std::move(a), false);
	}
	if (older && m.h.flags == REC_VERSIONS) {
		Msg a = msg(K_RECORD);
		a.h.flags = REC_VERSIONS2;
		a.data = versions();
		to(m.h.src, std::move(a), false);
	}
}

// other nodes' records passed on, unchanged; the newer version counts
void NodeProtocol::records_of_msg(const Msg &m)
{
	Reader r(m.data);
	const int32_t k = r.get<int32_t>();
	for (int i = 0; i < k && r.left >= 20; i++) {
		const int32_t x = r.get<int32_t>(), s = r.get<int32_t>();
		const bool rd = r.get<uint32_t>() != 0;
		learn(x, s, rd, r.get<uint64_t>());
	}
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
	if (!directory.told(src, rec.version, rec.counter))	// an older telling of it
		return;
	for (const Said &s : rec.requests) {
		auto it = requests.find(s.req_id);
		if (it == requests.end())		// a record does not start a request here: its values and
			continue;		// its client's polls do
		RequestState &c = it->second;
		if (s.attempt > c.attempt)
			new_attempt(c, s.attempt);
		c.heard.peers[src] = Peer{ s.attempt, s.done, s.usable };
		// R4: a node that had not the value answered with its record and what its "no" means: it
		// makes such values and is beyond this one (it says so itself, name by name), or has no
		// usable state, or neither (it has not got there, or it only takes the value as input too).
		if (m.h.flags == REC_NO && m.h.req_id == s.req_id && s.attempt == c.attempt)
			for (Name n : names) {
				const bool is_beyond = n.kind & NAME_BEYOND;
				n.kind &= (uint8_t)~NAME_BEYOND;
				if (std::find(c.wait.block.begin(), c.wait.block.end(), n) == c.wait.block.end())
					continue;
				Answer a = NOT_YET;
				if (makes(rec.shard, n))
					a = !s.usable ? NO_HOPE : is_beyond ? PASSED : NOT_YET;
				c.wait.no[n][src] = a;
			}
	}
}

// R9, the node's side. An assignment carries the version of this node's record its client saw,
// and for each request the node that stays on the shard this node leaves, with how far that
// node's record said its state is. Not taken: the record has changed since; or this node holds a
// usable state of some request and the node named for it is not farther on than this node is
// now (a later attempt; in the same attempt more steps done; as many and a lower number). A state
// farther on along the same chain is all that this one could become, so nothing is lost by
// leaving; and since every node that leaves names one that is farther on in this one order, the
// farthest of a shard never leaves, whatever several clients believe at the same time.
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
			for (const Keep &kp : keep) {
				if (kp.req_id != k || kp.node < 0 || kp.node == id)
					continue;
				if (!set.keep_far)
					stays = stays || kp.node < id;
				else
					stays = stays || kp.attempt > c.attempt ||
						(kp.attempt == c.attempt && (kp.done > c.state.done || (kp.done == c.state.done && kp.node < id)));
			}
			no = no || !stays;
		}
		if (no) {
			counts.refused++;
			Msg a = msg(K_RECORD);
			a.h.flags = REC_REFUSE;
			a.h.to = q;
			counter++;
			a.data = pack_record(record(true));
			answer(m.h.src, std::move(a), false);
			return;
		}
	}
	counts.moves++;
	logf("assigned to shard %d (was on %d) by %d", q, shard, m.h.src);
	move_to(q, stores.count(q) ? -1 : m.h.pos);
}

// to another shard: every state goes; the new record is told to the old neighbours too
void NodeProtocol::move_to(int q, int from)
{
	std::vector<int> whom = directory.neighbours(shard);
	for (auto &[k, c] : requests)
		drop_state(c);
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
	if (!ok) {		// the shard could not be fetched: back to the home shard (R1); the client,
				// seeing the shard still empty, assigns again. The home shard itself: loaded
				// again after a while (no client assigns a node to the shard it is on)
		logf("could not load shard %d", shard);
		if (shard != lay.home(id) && stores.count(lay.home(id)))
			move_to(lay.home(id), -1);
		else if (shard == lay.home(id) && !ready)
			load_again = now + lay.ns(set.load_retry_ms);
		return;
	}
	ready = true;
	record_version++;
	logf("ready on shard %d", shard);
	tell(REC_PERIODIC, directory.neighbours(shard));
}

void NodeProtocol::stored(uint64_t t, int shard_)
{
	now = t;
	stores.insert(shard_);
}
