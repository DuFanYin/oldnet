// The records exchanged between nodes (RecordExchange, record_exchange.cpp; docs/protocol.md, "Records"): this node's
// record told (Tell: to its neighbours on news of it and once more a poll period after, to the nodes that become ready
// or ask for it, in answer to a poll or to an assignment it refuses), a node's record asked for (by a node that depends
// on it and has not heard from it: Contacts::probes_due), the directory's anti-entropy (a digest of the versions here,
// told to one node every poll period; the versions of the groups that differ, and the records newer here, back), the
// records a node that became ready is told, a node told that its record here is newer, and a record learned into the
// directory (each request's records of that node go with the one before). Delivery's: a rule, it holds no KV cache; the
// directory, the node's own record and where it is are the node's things (directory.h, own_record.h, assignment.h).
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/layout.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/assignment/assignment.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/delivery/request_delivery.h"
#include "protocol/node/delivery/own_record.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/settings.h"

namespace protocol {

class RecordExchange {
public:
	RecordExchange(const Layout &layout, const Link &link, const Settings &set, int id, const NodeClock &clock, NodeCounts &counts,
		       Directory &directory, Assignment &assignment, OwnRecord &own_record, Transport &transport,
		       std::map<uint32_t, RequestDelivery> &requests)
		: layout(layout), link(link), set(set), id(id), clock(clock), counts(counts), directory(directory), assignment(assignment),
		  own_record(own_record), transport(transport), requests(requests)
	{
	}

	// Tell: this node's record (OwnRecord), one more telling of it, to whom (why: REC_*); a coordinator's poll answered, the
	// way it came (with the shards its storage holds, the locations of the poll's request's checkpoints, and what this
	// node has of the nodes the poll asked of: about)
	void tell(uint16_t why, const std::vector<int> &whom, uint32_t echo = 0, uint32_t request_id = 0,
		  const std::vector<int> &about = {});
	// ... to its neighbours (OwnRecord::neighbours), which have its news then (OwnRecord::news); on news of it, and once
	// more at the poll period after (retell)
	void tell_neighbours(uint16_t why);
	bool tell_news();	// told now
	void retell();
	// node x's record asked for (rec_ask: a question, Transport::ask_to), and another node's question answered the way
	// it came
	void ask(int x);
	void answer_ask(const ReturnPath &from);
	void answer_poll(const ReturnPath &from, uint32_t echo, uint32_t request_id, const std::vector<int> &about);
	// Assign refused (rec_refuse): this node's record, to the assigning coordinator the way the assignment came, as a
	// poll's answer (the coordinator takes it as one), its request named and the shard refused
	void refuse(const ReturnPath &from, uint32_t request_id, int32_t shard);
	// Anti-entropy: the digest told, every poll period; another node's digest, versions, records (MsgKind::record by why)
	void versions_due();
	void digest_msg(const Msg &m);
	void versions_msg(const Msg &m);
	void records_of_msg(const Msg &m);
	// Node x became ready on shard q (rec_ready): told this node's record and its neighbours', at this node's turn among
	// q's neighbours (answers_due, every tick): so many of them answer in a tick that what comes to x of it is
	// ready_answers_a_tick datagrams at most (link.h), however many neighbours it has
	void ready_answer(int x, int32_t q);
	void answers_due();
	// a node whose record here is newer than the one it told is told the one here
	void older_record(int src);
	// node x's record into the directory; a record of an earlier life of this node, newer than its own
	void learn(int x, int32_t shard, bool ready, uint64_t version);
	void learnt_self(uint64_t seen);

private:
	void answer_ready(int x, int32_t q);
	struct ReadyAnswer {
		int x = -1;
		int32_t q = -1;
		uint64_t at = 0;	// when it is answered
	};
	std::vector<ReadyAnswer> ready_answers;	// the nodes that became ready, answered at this node's turn
	Msg told_record(uint16_t why, uint32_t echo, uint32_t request_id, const std::vector<int> &about, int32_t refused = -1);

	const Layout &layout;
	const Link &link;
	const Settings &set;
	const int id;
	const NodeClock &clock;
	NodeCounts &counts;
	Directory &directory;
	Assignment &assignment;
	OwnRecord &own_record;
	Transport &transport;
	std::map<uint32_t, RequestDelivery> &requests;
};

}	// namespace protocol
