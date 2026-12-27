// Who holds a value and who is to make it, by what is heard of the others and by who is where: what a node's record
// says of a name, the nodes a want is asked of and the asker's place among them. Functions of what they read; how far
// each node's log is, is kept by who asks (Far).
#pragma once
#include <cstdint>
#include <vector>

#include "protocol/base/env.h"
#include "protocol/base/graph.h"
#include "protocol/base/names.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/placement.h"
#include "protocol/exchange/far.h"
#include "protocol/exchange/fetch.h"

namespace protocol {

// ---- what a node's record says of a name (e: its entry)
// request: the one the lane computes; its values are judged by what each node says of its lane, for that request.
// nullptr: values of no lane (the weights, the headers), judged by what a node says of itself alone, as for a node at a
// request's start.
//
// held_by: the record that says whether the node holds a value (nullptr: nothing fresh from it, or it speaks of another
// request).
inline const LaneRecord *held_by(const Evidence &ev, const Entry &e, uint64_t now, const RequestId *request)
{
	if (!request)
		return &at_start;
	return ev.fresh(e, now) && e.said.request == *request ? &e.said.rec : nullptr;
}
// made_by: node x's record that says whether it is to make a value (nullptr: nothing fresh from it). A node that does
// not compute the lane's request yet counts as at the request's start: the ask tells it of the request.
inline const LaneRecord *made_by(const Evidence &ev, int32_t x, uint64_t now, const RequestId *request) { return !request ? &at_start : ev.fresh_record(x, *request, now); }
// what x says of n: a node by its record (Graph), a requester its request and the tokens it collected
bool holds(const Env &env, const Evidence &ev, uint64_t now, int32_t x, const Entry &e, const Name &n, const RequestId *request);
bool makes(const Env &env, const Evidence &ev, uint64_t now, int32_t x, const Entry &e, const Name &n, const RequestId *request, bool soon = false);
Maker maker(const Env &env, const Evidence &ev, uint64_t now, int32_t x, const Entry &e, const Name &n, const RequestId *request);
// Puts into `far` how far node x says its log is. It reads the same record as holds, for the same stage
// (Graph::logs_stage), so that the nodes that hold a step's values by the order are those that hold them by their
// record.
void log_says(const Env &env, const Evidence &ev, uint64_t now, Far &far, int32_t x, const RequestId *request);

// ---- of whom (shard: the one this node is on; -1: none)
// The nodes a want is asked of, as Graph::candidates describes them: for a value, by its name; for one wanted to fill
// its stage's log, the nodes whose storage may hold that log; for the request itself, every node and the requester. No
// list of them is built: they are visited from a place on (near, by_name), so a lookup costs the same however many they
// are.
Candidates candidates_of(const Env &env, int32_t shard, const Want &w);
// All of them as a list: only for verifying (whom) and for the tests, which look at each.
std::vector<int32_t> candidates(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, const Want &w);
// Whether candidate x can be asked: it is not this node, and a requester only once heard (its address comes with what
// it sends).
inline bool candidate(const Env &env, const Evidence &ev, int32_t x) { return x >= 0 && x != env.id && (env.layout.is_node(x) || ev.heard_of(x)); }
// The candidates near the asker's place, in the candidates' order: at most near_most nodes, from where the asker's turn
// begins (Placement::spread), wrapping; the requester, if they have one; and the hint. Who holds a value, or is to make
// it, is looked for among these where no index of holders is kept (Far). A node past them holds it no less, and is
// asked in its turn by name.
constexpr int near_most = 32;
std::vector<int32_t> near(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, const Want &w, uint32_t turn);
// How many of the nodes near it answer and say their storage holds the whole `unit` is a range of (a shard's weights, a
// stage's tables): it is pulled from that many at once.
int storing(const Env &env, const Evidence &ev, const Placement &placement, int32_t shard, uint64_t now, const Name &unit);
// its place among its stage's nodes: whom of several alike it asks
uint32_t place(const Env &env, const Placement &placement, int32_t shard);

}	// namespace protocol
