// BulkPulling (bulk_pulling.h): what is of a KV cache's size, a checkpoint or a KV cache, pulled from the nodes
// that hold one, one copy (docs/protocol.md, "Where a shard's KV cache comes from"), a window of pieces at a time at this
// node's pace (In flight, at the taker).
#include "protocol/node/delivery/bulk_pulling.h"

#include <algorithm>

#include "protocol/node/delivery/node_request.h"
#include "protocol/node/delivery/pushing_nodes.h"
#include "protocol/relay.h"


namespace protocol {

// Whom something large that several nodes hold is asked of (the start's checkpoint, checkpoint_asked; a KV cache,
// kv_cache_asked): of the nodes that can have it (can), in the one order (NodeContext::ask_order; has: the evidence of each; the nodes that push their
// shard's output last), those asked before (tried) again and those again() says (one said it is in flight), and one
// more not asked before, unless enough (one asked before is waited for still, or it is in flight): one copy comes,
// not one from each location. The one added: for the caller to add to its tried.
BulkPulling::Locations BulkPulling::ask_locations(const NodeRequest &c, std::vector<int> can, uint64_t key,
						const std::function<int(int)> &has, const std::set<int> &tried, bool enough,
						const std::function<bool(int)> &again) const
{
	Locations h;
	for (int x : node.ask_order(std::move(can), key, has, [&](int x) { return pushes_here(c, x, true, node); }))
		if (tried.count(x) || again(x))
			h.ask.push_back(x);
		else if (!enough) {
			enough = true;
			h.added = x;
			h.ask.push_back(x);
		}
	return h;
}

// The attempt's start, and whom it is asked of (in the one order, as a value's pieces are pulled): of the locations there that have not said
// they have not it, the best first (one that said it is in flight, or that its coordinator told of: it said it has it;
// on the shard; near; not pushing the shard's output; by number), and one more once none of those asked before is
// waited for (its answer overdue twice in a row: the first time it is asked once more, as a value's node is; or a
// poll period since it answered without saying it has not), those asked before again as they are due (AskedPeers::ask_due); a
// location's "not here" has the next one asked at once (answer_in). One copy comes, not one from every location: no
// more is asked while one there says it is in flight, and one more only when the first says nothing in that time (its
// storage slow, its process stopped, its link down, or busier than its last answer showed). None there that has not
// said: every location.
std::vector<int> BulkPulling::checkpoint_asked(NodeRequest &c, const ValueName &n)
{
	const uint64_t now = node.now();
	const std::vector<int> locations = c.recovery.locations(n, node, attempt_start(c.attempt));
	auto said = [&](int x) {
		const PullReply a = c.values.reply(n, x);
		return a == PullReply::none ? 0 : a == PullReply::has || a == PullReply::in_flight ? 2 : 1;
	};
	std::vector<int> can;
	bool in_flight = false;
	for (int x : locations) {
		if (x == node.id || !node.layout.is_node(x) || !node.contacts.alive(x, now) || said(x) == 1)
			continue;
		can.push_back(x);
		in_flight = in_flight || said(x) == 2;
	}
	if (can.empty())
		return locations;
	const PiecePull *f = c.values.piece_pull(n);
	const std::set<int> none;
	const std::set<int> &tried = f ? f->tried : none;
	auto told = [&](int x) { return c.recovery.told_location(x); };
	auto waited_for = [&](int x) {	// asked, and not yet late twice in a row (a pull or its answer lost: once more first)
		return !c.asked.ask_due(x, node.clock, node.set) || (c.asked.pulled(x) && c.asked.unanswered(x) == 0);
	};
	const bool enough = in_flight || std::any_of(can.begin(), can.end(), [&](int x) { return tried.count(x) && waited_for(x); });
	const Locations h = ask_locations(c, std::move(can), name_key(n),
				      [&](int x) { return said(x) == 2 || told(x) ? 2 : node.directory[x].shard == n.at ? 1 : 0; }, tried, enough,
				      [&](int x) { return said(x) == 2; });
	if (h.added >= 0)
		c.values.tried(n, h.added);
	return h.ask;
}

// In flight, at the taker: a piece of a checkpoint or a KV cache came from src, of those asked: those asked before
// it and not come are missing, a trip is timed (IncomingValue::came; trip: 0, none), and the rest asked
void BulkPulling::piece_came(int src, uint64_t trip, std::map<uint32_t, NodeRequest> &requests)
{
	if (trip)
		down.timed(src, trip);
	ask_pieces(requests);
}

// In flight, at the taker: the rest of what comes to it in pieces, asked of each giver by piece (PullMode::these), so that
// the pieces asked and not come are at most its window (Downlink::window, of the longest trip among the givers asked):
// its link down, not its givers', sets the pace, however many give at once, and a value to it waits behind a
// millisecond of them at most. Asked a batch at a time (a millisecond of the link, or a quarter of the window if
// more; less only for the last of one) once there is room for it; what it takes as its KV cache before the copies it
// keeps, those of one kind in turn, a batch each; of each, the missing pieces first, then the next in order.
void BulkPulling::ask_pieces(std::map<uint32_t, NodeRequest> &requests)
{
	const uint64_t now = node.now();
	struct T {
		NodeRequest *c;
		ValueName n;
		const IncomingValue *k;
		int src;
	};
	std::vector<T> by[2];
	int waiting = 0;
	for (auto &[r, c] : requests)
		for (const auto &[n, k] : c.values.all_incoming()) {
			if (!ValueRoles::bulk(n) || k.from.empty() || !k.asked.rounds)
				continue;
			waiting += k.asked.waiting;
			const int cls = bulk_class(c, n, checkpoints, node);
			if (cls >= 0 && node.contacts.alive(k.from.begin()->first, now) && k.to_ask() > 0)
				by[cls].push_back(T{ &c, n, &k, k.from.begin()->first });
		}
	std::vector<T> &ts = by[0].empty() ? by[1] : by[0];
	if (ts.empty())
		return;
	uint64_t trip = 0;
	for (const T &t : ts)
		trip = std::max(trip, down.trip_of(t.src));
	const int window = down.window(trip), batch = std::max(link.burst_pieces(), window / 4);
	int room = window - waiting;
	for (size_t j = 0; j < ts.size(); j++) {
		const T &t = ts[(down.turn + j) % ts.size()];
		if (room < std::min(batch, t.k->to_ask()))
			break;
		down.turn = (down.turn + j + 1) % ts.size();
		const int before = t.k->asked.waiting;
		int asked_again = 0;
		PullItem w = t.c->values.ask_pieces(t.n, batch, now, asked_again);
		if (!w.count)
			continue;
		room -= t.k->asked.waiting - before;
		counts.repaired += (uint64_t)asked_again;
		counts.repaired_bytes += (uint64_t)asked_again * (uint64_t)link.datagram_max;
		counts.bulk_asks++;
		Msg m = transport.msg(MsgKind::pull, t.c->id, t.c->attempt, t.c->coordinators.age(now));
		encode(m, PullMsg{ 0, { w } });
		// the way its pieces come: straight, or through the node that passes them on (the giver answers the way
		// the ask came): one copy of the ask and of its answer
		if (const int r = t.k->asked.via; r >= 0 && r != t.src && node.set.relay)
			transport.to(r, relay_wrap(transport.msg(MsgKind::relay), t.src, m), false);
		else
			transport.to(t.src, std::move(m), false);
	}
}

// The attempt's start, Where: a checkpoint partly in (or a KV cache given, node_states.cpp), its pieces of the node they came
// from (its copy: another node's may not be of the same bytes), the rest asked of it at this node's pace (ask_pieces).
// The pieces asked and not come are missing, and asked again, when nothing came for missing_timeout_ms and as long as
// that node's answers take, once some came since the last ask; when nothing came since it, after ask_after_ms; not
// before the time that node said they wait on its link up till (told). Of a node that has failed, or has said it has
// not it, or has sent nothing asked, nor said it waits, for failure_timeout_ms, no more: what came of it goes, and a
// checkpoint waited for is pulled again. One it takes no more (it has it, or no longer pulls or keeps it): what came
// of it goes.
void BulkPulling::review_pieces(NodeRequest &c, const ValueName &n)
{
	const uint64_t now = node.now();
	const IncomingValue *k = c.values.incoming_of(n);
	if (!k || k->from.empty())
		return;
	const int src = k->from.begin()->first;
	const PullReply said = c.values.reply(n, src);
	const IncomingValue::BulkPull &a = k->asked;
	if (bulk_class(c, n, checkpoints, node) < 0 || !node.contacts.alive(src, now) || (said != PullReply::none && said != PullReply::has && said != PullReply::in_flight) ||
	    (a.waiting > 0 && node.clock.reached(std::max(a.since, a.told) + ms_ns(node.set.failure_timeout_ms)))) {
		c.values.drop_incoming(n);
		c.values.pieces_dropped(n);
		return;
	}
	if (a.waiting <= 0)
		return;
	const uint64_t answer = std::max(down.trip_of(src), down.last_trip(src));
	const uint64_t due = std::max(a.came_t >= a.t ? a.came_t + ms_ns(node.set.missing_timeout_ms) + answer : a.t + ms_ns(node.set.ask_after_ms), a.told);
	if (!node.clock.reached(due))
		return;
	counts.pulled_pieces++;
	c.values.all_missing(n);
}

// In flight, at the taker, each tick: of what comes to it in pieces, what goes and what is taken for missing
// (review_pieces), then the rest asked (ask_pieces)
void BulkPulling::tick(std::map<uint32_t, NodeRequest> &requests)
{
	for (auto &[r, c] : requests) {
		std::vector<ValueName> ns;
		for (const auto &[n, k] : c.values.all_incoming())
			if (ValueRoles::bulk(n))
				ns.push_back(n);
		for (const ValueName &n : ns)
			review_pieces(c, n);
	}
	ask_pieces(requests);
}

// ---- A KV cache asked for (KV cache transfer)

// KV cache transfer, every tick: a node without a KV cache asks; so does one whose KV cache cannot progress (it is kept and said to
// be so, until a node of the same shard gives its own, whole, or a greater attempt comes: Follow the attempt), and one
// that has waited a poll period while a node of its shard is farther on (lags: a hint; taking a KV cache farther on loses
// nothing). When everything has stopped (a shard without a node), the nodes of a shard come to hold the same KV cache of
// every request, and all but one can go
void BulkPulling::ask_kv_cache(NodeRequest &c)
{
	const uint64_t now = node.now();
	if (c.kv_cache.held() && !c.wait.lost() && !KvCacheTransfer::lags(c, node)) {
		c.transfer.asking_ends();
		return;
	}
	if (node.set.kv_cache_transfer && node.clock.reached(c.transfer.t_asked() + c.transfer.gap()) && !c.transfer.in_flight(c, node)) {
		c.transfer.asks(now, node.set);
		Msg q = transport.msg(MsgKind::kv_cache_ask, c.id, c.attempt, c.coordinators.age(now));
		encode(q, KvCacheAskMsg{ c.kv_cache.held() ? c.kv_cache.done() : no_step });	// only a KV cache farther on is of use
		for (int x : kv_cache_asked(c))
			transport.ask_to(x, Msg(q));
	}
}

// KV cache transfer: a node without a KV cache that can progress of a request asks the nodes of its own
// shard for theirs; one whose KV cache can progress gives it whole, taken between two steps. It asks
// them as a checkpoint is asked of its locations (ask_locations): those whose record says they are
// farther on first, one more each time, those asked before again (a question or its answer may be
// lost). One copy comes, not one from each node of the shard: a KV cache is large, and a second copy
// adds to the links what the first is waiting behind. The KV cache goes as a checkpoint goes (In flight): in pieces,
// behind everything else its giver sends, said to be in flight and until when; while it is, the node asks no other
// (KvCacheTransfer::in_flight).
std::vector<int> BulkPulling::kv_cache_asked(NodeRequest &c)
{
	std::vector<int> can;
	for (int x : node.directory.ready_on(node.shard))
		if (x != node.id && node.layout.is_node(x))
			can.push_back(x);
	auto farther = [&](int x) {
		const PeerStatus *p = c.peers.of(x);
		return p && p->attempt == c.attempt && p->can_progress && (!c.kv_cache.held() || p->done > c.kv_cache.done());
	};
	const Locations h = ask_locations(c, std::move(can), c.id, [&](int x) { return farther(x) ? 1 : 0; }, c.transfer.tried(),
				      false, [](int) { return false; });
	if (h.added >= 0)
		c.transfer.tries(h.added);
	return h.ask;
}


}	// namespace protocol
