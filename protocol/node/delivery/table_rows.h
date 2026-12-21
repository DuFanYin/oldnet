// The rows of the tables a stage reads (v_rows W(g, i); model/tables.h; docs/protocol.md, "Tables") of a request's step, on
// a node of that stage that does not hold them (Layout::holds_tables): pulled of the nodes that do (TableRowsPulling), which
// read them of their storage for it (TableRowsGiving). The ask carries the tokens they are of, so that the giver needs
// nothing of the request. A step waits for its rows before it begins, and they are small (a few datagrams a token): they
// go in lane now, in pieces as the request itself; what is missing of them is asked again, of the same node.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "protocol/node/delivery/give_queue.h"
#include "protocol/io.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/pieces.h"
#include "protocol/node/base/node_log.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/request/computing.h"

namespace protocol {

// At the taker: a step's rows of each request at a time, asked of one node that holds the tables at a time, in the order
// of NodeContext::ask_order
class TableRowsPulling : public StepRowsSource {
public:
	TableRowsPulling(const NodeContext &node, const Link &link, NodeCounts &counts, Transport &transport, const Downlink &down)
		: node(node), link(link), counts(counts), transport(transport), down(down)
	{
	}
	// StepRowsSource; the rows of another step of the request, asked before, go
	std::optional<std::vector<char>> take(const NodeRequest &c, int32_t i, int T, std::vector<int32_t> &&tokens) override;
	// A MsgKind::rows came: a piece of rows coming, or a node's word that it gives none (the next node asked). The request
	// whose step's rows it made whole (the loop schedules it), if it did
	std::optional<uint32_t> piece_in(Msg &m);
	// Each tick: what is due of each step's rows coming (as bulk_due: nothing came since the ask, ask_after_ms after it, the
	// next node asked; some came, missing_timeout_ms and the node's answer time after the last, the rest asked again of it)
	void tick();
	// none of the nodes that hold the tables of this node's stage has been alive for failure_timeout_ms while rows were
	// coming: its shard cannot be computed here (as a load that failed)
	bool failed() const;
	void forget(uint32_t request_id);	// the request is over here
	void stop();				// the node leaves its shard: what comes goes

private:
	struct Coming {
		RequestTag tag;
		ValueName name;		// v_rows W(g, i)
		int T = 0;
		std::vector<int32_t> tokens;
		int node = -1;		// asked of it last (-1: none could be)
		uint64_t asked = 0;	// then
		uint64_t told = 0;	// it said it gives them in its turn, about then: waited for as if asked then
		std::set<int> passed;	// the nodes asked that gave none, or sent nothing: asked again once every other was
		IncomingValue in;
		std::optional<std::vector<char>> whole;
	};
	void ask(Coming &k, bool next);	// of the next node (next), or of the same the pieces not here

	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	Transport &transport;
	const Downlink &down;
	std::map<uint32_t, Coming> coming;	// by request
	uint64_t no_holder_since = 0;
};

// At the giver
class TableRowsGiving {
public:
	TableRowsGiving(const NodeContext &node, const Link &link, NodeCounts &counts, Transport &transport, NodeStorage &storage)
		: node(node), link(link), counts(counts), transport(transport), storage(storage)
	{
	}
	// A MsgKind::rows_ask: read of the storage for the asker (NodeStorage::rows_read), if this node holds the tables of
	// that stage by the layout and reads fewer than rows_reads_most (io.h); while it reads as many, the ask waits its turn
	// (GiveQueue), the asker told about how long (NotGiven, queued: as many reads before it as wait ahead, each as long as
	// the last); not holding them, word that it gives none (NotGiven)
	void ask_in(const Msg &m, const ReturnPath &from);
	// read (Node::rows_read_done): the pieces asked given, the way the ask came, and the bytes not kept (asked again, read
	// again); not read: none given
	void read_done(uint32_t request_id, int g, int32_t step, bool ok, std::vector<char> &&data);

private:
	struct Reading {
		uint32_t request_id = 0;
		PullItem what;
		ReturnPath to;
		uint64_t since = 0;	// begun then
	};
	void none(uint32_t request_id, const ValueName &n, const ReturnPath &to, int32_t why, uint32_t wait_ms = 0) const;
	void read(uint32_t request_id, RowsAsk &&a, const ReturnPath &from);
	struct WaitingAsk {
		uint32_t request_id = 0;
		RowsAsk a;
	};
	GiveQueue<WaitingAsk> waiting;	// the asks waiting their turn

	const NodeContext &node;
	const Link &link;
	NodeCounts &counts;
	Transport &transport;
	NodeStorage &storage;
	std::vector<Reading> reading;	// rows_reads_most at most
	uint64_t read_ns = 0;		// how long the last read took
};

}	// namespace protocol
