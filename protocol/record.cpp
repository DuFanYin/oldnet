// A node's record and the directory (R1, R5), and the node's side of an assignment (R9).
//
// The record is written by its node alone: the shard it is on, whether it is ready, a version that
// grows with every change of either (and with a restart), and for each request its attempt, the
// last step done and whether its state is usable. Every definition of the model is a function of
// records; there is nothing else to agree on. What a node has of the others' records is its
// directory, used only to decide whom to ask and whom to tell.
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
		r.requests.push_back(Said{ k, c.attempt, c.has_state ? c.done : NO_STATE, said_usable(c) });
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

std::vector<int> NodeProtocol::stage_holders(int g) const
{
	std::vector<int> out;
	for (int n = 0; n < lay.N; n++)
		if (n != id && directory[n].shard >= 0 && lay.stage(directory[n].shard) == g && directory[n].ready)
			out.push_back(n);
	return out;
}

std::vector<int> NodeProtocol::holders(int q) const
{
	std::vector<int> out;
	for (int n = 0; n < lay.N; n++)
		if (n != id && directory[n].shard == q && directory[n].ready)
			out.push_back(n);
	return out;
}

// The neighbours of shard q: the nodes on the shards it exchanges values with, its stage's and the
// same rank's of the stages before and after (the last stage and stage 0 are adjacent). Those the
// directory has there, and those whose home is there (how an empty directory starts).
std::vector<int> NodeProtocol::neighbours(int q) const
{
	const int g = lay.stage(q), k = lay.rank(q);
	auto near = [&](int s) { return s >= 0 && (lay.stage(s) == g || s == lay.shard(g + 1, k) || s == lay.shard(g - 1, k)); };
	std::vector<int> out;
	for (int n = 0; n < lay.N; n++)
		if (n != id && (near(directory[n].shard) || near(lay.home(n))))
			out.push_back(n);
	return out;
}

void NodeProtocol::learn(int n, int32_t shard_, bool ready_, uint32_t version)
{
	if (n < 0 || n >= lay.N || n == id || version <= directory[n].version)
		return;
	directory[n].shard = shard_;
	directory[n].ready = ready_;
	directory[n].version = version;
	directory[n].counter = 0;
}

// Anti-entropy of the directory: every poll period a node tells one node picked at random the
// versions of the records it has; the two send each other the records the other lacks.
void NodeProtocol::versions_due()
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
		w.put<uint32_t>(x == id ? record_version : directory[x].version);
	m.data = std::move(w.d);
	to(n, std::move(m), false);
}

void NodeProtocol::record_msg(const Msg &m)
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
			const uint32_t theirs = r.get<uint32_t>(), mine = x == id ? record_version : directory[x].version;
			older = older || theirs > mine;
			if (mine <= theirs)
				continue;
			w.put<int32_t>(x);
			w.put<int32_t>(x == id ? shard : directory[x].shard);
			w.put<uint32_t>(x == id ? ready : directory[x].ready);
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
				v.put<uint32_t>(x == id ? record_version : directory[x].version);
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
	learn(src, rec.shard, rec.ready, rec.version);
	DirectoryEntry &d = directory[src];
	if (rec.version != d.version || rec.counter <= d.counter)	// an older telling of it
		return;
	d.counter = rec.counter;
	for (const Said &s : rec.requests) {
		auto it = requests.find(s.req_id);
		if (it == requests.end())		// a record does not start a request here: its values and
			continue;		// its client's polls do
		RequestState &c = it->second;
		if (s.attempt > c.attempt)
			new_attempt(c, s.attempt);
		c.peers[src] = Peer{ s.attempt, s.done, s.usable };
		// R4: a node that had not the value answered with its record and what its "no" means: it
		// makes such values and is beyond this one (it says so itself, name by name), or has no
		// usable state, or neither (it has not got there, or it only takes the value as input too).
		if (m.h.flags == REC_NO && m.h.req_id == s.req_id && s.attempt == c.attempt)
			for (Name n : names) {
				const bool is_beyond = n.kind & NAME_BEYOND;
				n.kind &= (uint8_t)~NAME_BEYOND;
				if (std::find(c.block.begin(), c.block.end(), n) == c.block.end())
					continue;
				Answer a = NOT_YET;
				if (makes(rec.shard, n))
					a = !s.usable ? NO_HOPE : is_beyond ? PASSED : NOT_YET;
				c.no[n][src] = a;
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
		bool no = m.h.aux2 != record_version;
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
						(kp.attempt == c.attempt && (kp.done > c.done || (kp.done == c.done && kp.node < id)));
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
	logf("assigned to shard %d (was on %d) by %d", q, shard, m.h.src);
	move_to(q, stores.count(q) ? -1 : m.h.pos);
}

// to another shard: every state goes; the new record is told to the old neighbours too
void NodeProtocol::move_to(int q, int from)
{
	std::vector<int> whom = neighbours(shard);
	for (auto &[k, c] : requests)
		drop_state(c);
	shard = q;
	ready = false;
	record_version++;
	load_epoch++;
	cmp.load(q, from, load_epoch);
	for (int n : neighbours(shard))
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
				// seeing the shard still empty, assigns again
		logf("could not load shard %d", shard);
		if (shard != lay.home(id) && stores.count(lay.home(id)))
			move_to(lay.home(id), -1);
		return;
	}
	ready = true;
	record_version++;
	logf("ready on shard %d", shard);
	tell(REC_PERIODIC, neighbours(shard));
}

void NodeProtocol::stored(uint64_t t, int shard_)
{
	now = t;
	stores.insert(shard_);
}
