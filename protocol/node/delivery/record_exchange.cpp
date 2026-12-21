// Records exchanged (record_exchange.h).
#include "protocol/node/delivery/record_exchange.h"

#include <algorithm>


namespace protocol {

// This node's record told (why: REC_*), one more telling of it (OwnRecord::next_record). What goes to a coordinator (a
// poll's answer; an assignment refused, with the shard it named) has the shards its storage holds, and names its request
// (CoordinatorRoles)
Msg RecordExchange::told_record(uint16_t why, uint32_t echo, uint32_t request_id, const std::vector<int> &about, int32_t refused)
{
	Msg m = transport.msg(MsgKind::record, RequestTag{ request_id });
	RecordMsg r;
	r.why = why;
	r.echo = echo;
	r.refused = refused;
	r.record = own_record.next_record(why == rec_poll || why == rec_refuse, request_id, about);
	return record_msgs(m, r, (size_t)link.datagram_max).front();	// no names: one
}

void RecordExchange::tell(uint16_t why, const std::vector<int> &whom, uint32_t echo, uint32_t request_id, const std::vector<int> &about)
{
	const Msg m = told_record(why, echo, request_id, about);
	for (int n : whom)
		transport.to(n, Msg(m));
}

void RecordExchange::tell_neighbours(uint16_t why)
{
	own_record.news();
	tell(why, own_record.neighbours());
}

bool RecordExchange::tell_news()
{
	if (!own_record.news())
		return false;
	tell(rec_told, own_record.neighbours());
	return true;
}

void RecordExchange::retell()
{
	if (own_record.retell())
		tell(rec_told, own_record.neighbours());
}

void RecordExchange::ask(int x)
{
	Msg m = transport.msg(MsgKind::record);
	encode(m, RecordAskMsg{});
	transport.ask_to(x, std::move(m));
}

void RecordExchange::answer_ask(const ReturnPath &from)
{
	transport.answer(from, told_record(rec_told, 0, 0, {}));
}

void RecordExchange::answer_poll(const ReturnPath &from, uint32_t echo, uint32_t request_id, const std::vector<int> &about)
{
	transport.answer(from, told_record(rec_poll, echo, request_id, about));
}

void RecordExchange::refuse(const ReturnPath &from, uint32_t request_id, int32_t shard)
{
	transport.answer(from, told_record(rec_refuse, 0, request_id, {}, shard));
}

// Anti-entropy: every poll period, one node picked at random is told the digest of the versions of the records here
void RecordExchange::versions_due()
{
	if (layout.N < 2)
		return;
	const int n = directory.digest_to();
	Msg m = transport.msg(MsgKind::record);
	DigestMsg d;
	for (int g = 0; g < directory.groups(); g++)
		d.digests.push_back(directory.digest(g, assignment.version()));
	encode(m, d);
	transport.to(n, std::move(m));
}

// Told another node's digest: this node's versions of the groups whose digests differ go back
void RecordExchange::digest_msg(const Msg &m)
{
	DigestMsg theirs;
	if (!decode(m, directory.groups(), theirs))
		return;
	std::vector<int> differ;
	for (int g = 0; g < directory.groups(); g++)
		if (theirs.digests[g] != directory.digest(g, assignment.version()))
			differ.push_back(g);
	if (differ.empty())
		return;
	Msg a = transport.msg(MsgKind::record);
	encode(a, VersionsMsg{ false, directory.versions(directory.answered(differ, link.datagram_max), assignment.version()) });
	transport.to(m.h.src, std::move(a));
}

// Told the versions another node has of some groups: the records of them this node has newer go back to it
// (rec_of, as many as a datagram holds); of the groups where it has some newer, this node's versions go back
// too (rec_versions2), unless they were themselves an answer.
void RecordExchange::versions_msg(const Msg &m)
{
	VersionsMsg vs;
	if (!decode(m, layout.N, vs))
		return;
	const size_t room = records_of_room(link.datagram_max);
	std::vector<RecordOf> newer_here;
	std::vector<int> older;
	uint64_t seen = 0;
	for (const GroupVersions &g : vs.groups) {
		bool newer = false;
		for (size_t i = 0; i < g.versions.size(); i++) {
			const int x = g.group * digest_group + (int)i;
			const uint64_t theirs = g.versions[i], mine = directory.version_of(x, assignment.version());
			if (x == id && theirs > mine)	// a record of an earlier life of this node
				seen = std::max(seen, theirs);
			newer = newer || theirs > mine;
			if (mine <= theirs || newer_here.size() >= room)
				continue;
			newer_here.push_back(x == id ? RecordOf{ x, assignment.shard(), assignment.ready(), mine }
						     : RecordOf{ x, directory[x].shard, directory[x].ready, mine });
		}
		if (newer)
			older.push_back(g.group);
	}
	if (seen)
		learnt_self(seen);
	if (!newer_here.empty()) {
		Msg a = transport.msg(MsgKind::record);
		encode(a, RecordsOfMsg{ -1, false, std::move(newer_here) });
		transport.to(m.h.src, std::move(a));
	}
	if (!older.empty() && !vs.answer) {
		Msg a = transport.msg(MsgKind::record);
		encode(a, VersionsMsg{ true, directory.versions(Directory::fitting(older, 0, link.datagram_max), assignment.version()) });
		transport.to(m.h.src, std::move(a));
	}
}

// Node x became ready on shard q (rec_ready): answered at this node's turn, by its place among q's neighbours (its
// directory's, by number), ready_answers_a_tick / 2 of them a tick (two datagrams each): the k·P neighbours' answers come
// in k·P / 16 ticks, a few hundred milliseconds at most, and its room for small datagrams holds them
void RecordExchange::ready_answer(int x, int32_t q)
{
	std::erase_if(ready_answers, [&](const ReadyAnswer &a) { return a.x == x; });
	const std::vector<int> nb = directory.neighbours(q);
	const int64_t place = std::lower_bound(nb.begin(), nb.end(), id) - nb.begin(), turn = place / (ready_answers_a_tick / 2);
	if (turn == 0)
		answer_ready(x, q);
	else
		ready_answers.push_back(ReadyAnswer{ x, q, clock.now() + (uint64_t)turn * ms_ns(set.tick_ms) });
}

void RecordExchange::answers_due()
{
	const uint64_t now = clock.now();
	const auto later = std::stable_partition(ready_answers.begin(), ready_answers.end(), [&](const ReadyAnswer &a) { return a.at > now; });
	const std::vector<ReadyAnswer> due(later, ready_answers.end());
	ready_answers.erase(later, ready_answers.end());
	for (const ReadyAnswer &a : due)
		answer_ready(a.x, a.q);
}

// It is told this node's record, and the records this node has of the nodes on q's neighbouring shards, as many as a
// datagram holds (rec_of, step 1): within a few ticks, not a poll period, it knows its neighbours (who pushes, how far
// each is), and tells its record to those it did not know (records_of_msg), which then push to it
void RecordExchange::answer_ready(int x, int32_t q)
{
	tell(rec_told, { x });
	if (q < 0 || q >= layout.S)
		return;
	const size_t room = records_of_room(link.datagram_max);
	std::vector<RecordOf> rs;
	for (int y : directory.neighbours(q)) {
		if (y == x || !directory[y].version || !directory[y].ready)
			continue;
		if (rs.size() >= room)
			break;
		rs.push_back(RecordOf{ y, directory[y].shard, directory[y].ready, directory[y].version });
	}
	if (rs.empty())
		return;
	Msg a = transport.msg(MsgKind::record);
	encode(a, RecordsOfMsg{ -1, true, std::move(rs) });
	transport.to(x, std::move(a));
}

// other nodes' records passed on, unchanged; the newer version counts. In answer to this node's rec_ready
// (step 1): those it did not have on its neighbouring shards are told its record
void RecordExchange::records_of_msg(const Msg &m)
{
	RecordsOfMsg r;
	decode(m, r);
	uint64_t seen = 0;
	for (const RecordOf &o : r.records) {
		const int32_t x = o.node, s = o.shard;
		const bool rd = o.ready;
		const uint64_t v = o.version;
		if (x != id) {
			const bool fresh = directory[x].version == 0;
			learn(x, s, rd, v);
			if (fresh && r.answers_ready && assignment.ready() && rd && s >= 0 && s < layout.S) {
				const std::vector<int> nb = own_record.neighbours();
				if (std::find(nb.begin(), nb.end(), x) != nb.end())
					tell(rec_told, { x });
			}
			continue;
		}
		// this node's own record, as another node has it
		if (own_record.earlier_life(v, s, rd, r.counter_here))
			seen = std::max(seen, v);
	}
	if (seen)
		learnt_self(seen);
}

// A node whose record here is newer than the one it told, or of its version but not the same, is told the
// one here (rec_of, with its counter), once a poll period at most
void RecordExchange::older_record(int src)
{
	const uint64_t now = clock.now();
	if (!directory.tells_older(src, now, ms_ns(set.poll_ms)))
		return;
	const DirectoryEntry &e = directory[src];
	counts.told_older++;
	Msg a = transport.msg(MsgKind::record);
	encode(a, RecordsOfMsg{ e.counter, false, { RecordOf{ src, e.shard, e.ready, e.version } } });
	transport.to(src, std::move(a));
}

// Node x's record into the directory. A newer version means the node has since moved, restarted or
// loaded its shard: it holds no KV cache of the time of its last record, and what that record said of its
// progress, on the shard it was on, no longer counts.
void RecordExchange::learn(int x, int32_t shard, bool ready, uint64_t version)
{
	if (directory.learn(x, shard, ready, version))
		for (auto &[k, d] : requests) {
			NodeRequest &c = d.request;
			c.heard.peers.forget(x);
		}
}

// A record of an earlier life of this node is newer than its own (OwnRecord::earlier_life): it takes the incarnation
// after (Assignment::learnt_self), and tells its neighbours
void RecordExchange::learnt_self(uint64_t seen)
{
	assignment.learnt_self(seen);
	tell_neighbours(rec_told);
}

}	// namespace protocol
