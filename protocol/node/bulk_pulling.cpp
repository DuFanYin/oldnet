// BulkPulling (bulk_pulling.h): what is of a whole state's size, a checkpoint or a whole state, pulled from the nodes
// that hold one, one copy (docs/protocol.md, "Where a shard's state comes from"), a window of pieces at a time at this
// node's pace (On its way, at the taker).
#include "protocol/node/bulk_pulling.h"

#include <algorithm>

#include "protocol/node/node_request.h"
#include "protocol/relay.h"

using namespace base;

namespace protocol {

// Whom something large that several nodes hold is asked of (Get's checkpoint, checkpoint_asked; a whole state,
// state_asked): of the nodes that can have it (can), in the one order (NodeFacts::ask_order; has: the evidence of each; the nodes that push their
// shard's output last), those asked before (tried) again and those again() says (one said it is on its way), and one
// more not asked before, unless enough (one asked before is waited for still, or it is on its way): one copy comes,
// not one from each holder. The one added: for the caller to add to its tried.
BulkPulling::Holders BulkPulling::ask_holders(const NodeRequest &c, std::vector<int> can, uint64_t key,
						const std::function<int(int)> &has, const std::set<int> &tried, bool enough,
						const std::function<bool(int)> &again) const
{
	Holders h;
	for (int x : node.ask_order(std::move(can), key, has, [&](int x) { return c.pushes_here(x, true, node); }))
		if (tried.count(x) || again(x))
			h.ask.push_back(x);
		else if (!enough) {
			enough = true;
			h.added = x;
			h.ask.push_back(x);
		}
	return h;
}

// Get, and whom it is asked of (in the one order, as a value's pieces are pulled): of the holders there that have not said
// they have not it, the best first (one that said it is on its way, or that its client told of: it said it has it;
// on the shard; near; not pushing the shard's output; by number), and one more once none of those asked before is
// waited for (its answer overdue twice in a row: the first time it is asked once more, as a value's node is; or a
// poll period since it answered without saying it has not), those asked before again as they are due (AskedPeers::ask_due); a
// holder's "not here" has the next one asked at once (answer_in). One copy comes, not one from every holder: no
// more is asked while one there says it is on its way, and one more only when the first says nothing in that time (its
// storage slow, its process stopped, its link down, or busier than its last answer showed). None there that has not
// said: every holder.
std::vector<int> BulkPulling::checkpoint_asked(NodeRequest &c, const ValueName &n)
{
	const uint64_t now = node.now();
	const std::vector<int> holders = c.recovery.holders(n, node);
	auto said = [&](int x) {
		const PullReply a = c.wait.reply(n, x);
		return !a ? 0 : a == HAS || a == COMING ? 2 : 1;
	};
	std::vector<int> can;
	bool coming = false;
	for (int x : holders) {
		if (x == node.id || x >= node.lay.N || !node.contacts.there(x, now) || said(x) == 1)
			continue;
		can.push_back(x);
		coming = coming || said(x) == 2;
	}
	if (can.empty())
		return holders;
	const PiecePull *f = c.wait.piece_pull(n);
	const std::set<int> none;
	const std::set<int> &tried = f ? f->tried : none;
	auto told = [&](int x) { return node.set.any_holder && c.recovery.told_holder(n.step, x); };
	auto waited_for = [&](int x) {	// asked, and not yet late twice in a row (a pull or its answer lost: once more first)
		return !c.asked.ask_due(x, node.clock, node.set) || (c.asked.pulled(x) && c.asked.unanswered(x) == 0);
	};
	const bool enough = coming || std::any_of(can.begin(), can.end(), [&](int x) { return tried.count(x) && waited_for(x); });
	const Holders h = ask_holders(c, std::move(can), name_key(n),
				      [&](int x) { return said(x) == 2 || told(x) ? 2 : node.directory[x].shard == n.at ? 1 : 0; }, tried, enough,
				      [&](int x) { return said(x) == 2; });
	if (h.added >= 0)
		c.wait.tried(n, h.added);
	return h.ask;
}

// On its way, at the taker: a piece of a checkpoint or a whole state came from src, of those asked: those asked before
// it and not come are lost, a trip is timed (IncomingValue::came; trip: 0, none), and the rest asked
void BulkPulling::piece_came(int src, uint64_t trip, std::map<uint32_t, NodeRequest> &requests)
{
	if (trip)
		down.timed(src, trip);
	ask_pieces(requests);
}

// On its way, at the taker: the rest of what comes to it in pieces, asked of each giver by piece (WANT_THESE), so that
// the pieces asked and not come are at most its window (Downlink::window, of the longest trip among the givers asked):
// its link down, not its givers', sets the pace, however many give at once, and a value to it waits behind a
// millisecond of them at most. Asked a batch at a time (a millisecond of the link, or a quarter of the window if
// more; less only for the last of one) once there is room for it; what it takes as its state before the copies it
// keeps, those of one kind in turn, a batch each; of each, the pieces lost first, then the next in order.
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
		for (const auto &[n, k] : c.incoming.all()) {
			if (!ValueRoles::bulk(n) || k.from.empty() || !k.asked.rounds)
				continue;
			waiting += k.asked.waiting;
			const int cls = c.bulk_class(n, checkpoints, node);
			if (cls >= 0 && node.contacts.there(k.from.begin()->first, now) && k.to_ask() > 0)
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
		int lost = 0;
		PullItem w = t.c->incoming.ask(t.n, batch, now, lost);
		if (!w.count)
			continue;
		room -= t.k->asked.waiting - before;
		counts.repaired += (uint64_t)lost;
		counts.repaired_bytes += (uint64_t)lost * (uint64_t)link.datagram_max;
		counts.bulk_asks++;
		Msg m = transport.msg(K_PULL, t.c->id, t.c->attempt, t.c->client_age(now));
		m.h.aux = ms_field(0);
		m.data = pack_wants({ w });
		// the way its pieces come: straight, or through the node that passes them on (the giver answers the way
		// the ask came): one copy of the ask and of its answer
		if (const int r = t.k->asked.via; r >= 0 && r != t.src && node.set.relay)
			transport.to(r, relay_wrap(transport.msg(K_RELAY), t.src, m), false);
		else
			transport.to(t.src, std::move(m), false);
	}
}

// Get, Take and keep: a checkpoint partly in (or a whole state given, node_states.cpp), its pieces of the node they came
// from (its copy: another node's may not be of the same bytes), the rest asked of it at this node's pace (ask_pieces).
// The pieces asked and not come are lost, and asked again, when nothing came for quiet_ms and as long as that node's
// answers take (its last, its shortest if longer) once some came since the last ask (as it asked); when nothing came
// since it, after ask_after_ms (that node may be busy, or what crosses the network before its answer long: the ask itself
// may be lost); not before the time that node said they wait on its link up till (told: asked again, they waited
// there still, behind what it sends first). An answer slow to come is no reason to drop what came, nor a node
// that says what was asked waits on its link. Of a node that is gone, or has said it has not it, or has sent
// nothing asked, nor said it waits, for gone_ms (gone, to this node), no more: what came of it goes, and a
// checkpoint waited for is pulled again (Get); one pushed to this node is one copy less. One it takes no more (it has
// it, or no longer pulls or keeps it): what came of it goes.
void BulkPulling::review_pieces(NodeRequest &c, const ValueName &n)
{
	const uint64_t now = node.now();
	const IncomingValue *k = c.incoming.of(n);
	if (!k || k->from.empty())
		return;
	const int src = k->from.begin()->first;
	const PullReply said = c.wait.reply(n, src);
	const IncomingValue::BulkPull &a = k->asked;
	if (c.bulk_class(n, checkpoints, node) < 0 || !node.contacts.there(src, now) || (said && said != HAS && said != COMING) ||
	    (a.waiting > 0 && node.clock.reached(std::max(a.since, a.told) + ms_ns(node.set.gone_ms)))) {
		c.incoming.drop(n);
		c.wait.pieces_dropped(n);
		return;
	}
	if (a.waiting <= 0)
		return;
	const uint64_t answer = std::max(down.trip_of(src), down.last_trip(src));
	const uint64_t due = std::max(a.came_t >= a.t ? a.came_t + ms_ns(node.set.quiet_ms) + answer : a.t + ms_ns(node.set.ask_after_ms), a.told);
	if (!node.clock.reached(due))
		return;
	counts.pulled_pieces++;
	c.incoming.all_lost(n);
}

// On its way, at the taker, each tick: of what comes to it in pieces, what goes and what is taken for lost
// (review_pieces), then the rest asked (ask_pieces)
void BulkPulling::tick(std::map<uint32_t, NodeRequest> &requests)
{
	for (auto &[r, c] : requests) {
		std::vector<ValueName> ns;
		for (const auto &[n, k] : c.incoming.all())
			if (ValueRoles::bulk(n))
				ns.push_back(n);
		for (const ValueName &n : ns)
			review_pieces(c, n);
	}
	ask_pieces(requests);
}

// This shard's checkpoint n is at a dead end: remembered with the holders that said they have not, and the next
// farthest is taken (best_source)
void BulkPulling::checkpoint_dead_found(NodeRequest &c, const ValueName &n)
{
	c.recovery.dead_found(n.step, c.wait.missing(n));
	log.logf("request %u: its shard's checkpoint at step %d is at a dead end (attempt %llu), the last stage at %d",
	     c.id, n.step, (unsigned long long)attempt_count(c.attempt), c.top(node));
}

// ---- A whole state asked for (state transfer)

// State transfer, every tick. A state that cannot go on is kept and said to be so, until a node of the same shard
// gives its own, whole, or a greater attempt comes (Follow the attempt). A state so far behind the last stage that the
// values of its next step have most likely gone asks too: that is a guess, so it only asks (taking a state farther on
// loses nothing); it stays usable until it has pulled the value and found its dead end. So does one that has waited a
// poll period while a node of its shard is farther on: when everything has stopped (a shard without a node), the nodes
// of a shard come to hold the same state of every request, and all but one can go. False: the node holds no state and
// pulls no checkpoint to start from (Get), and nothing more is done for the request at this tick
bool BulkPulling::ask_state(NodeRequest &c)
{
	const uint64_t now = node.now();
	if (c.state.held() && !c.wait.stuck() && !behind(c) && !c.lags(node)) {
		c.recovery.asks_end();
		return true;
	}
	if (node.set.state_transfer && node.clock.reached(c.recovery.t_asked() + c.recovery.gap()) && !c.state_coming(node)) {
		c.recovery.asked(now, node.set);
		Msg q = transport.msg(K_STATE_REQ, c.id, c.attempt, c.client_age(now));
		q.h.step = (uint32_t)(c.state.held() ? c.state.done() : NO_STATE);	// only a state farther on is of use
		for (int x : state_asked(c))
			transport.ask_to(x, Msg(q));
	}
	return c.state.held() || c.fetching(checkpoints.of(c.id), node);
}

// State transfer: a node without a usable state of a request asks the nodes of its own
// shard for theirs; one whose state is usable gives it whole, taken between two steps. It asks
// them as a checkpoint is asked of its holders (ask_holders): those whose record says they are
// farther on first, one more each time, those asked before again (a question or its answer may be
// lost). One copy comes, not one from each node of the shard: a state is large, and a second copy
// adds to the links what the first is waiting behind. The state goes as a checkpoint goes (On its way): in pieces,
// behind everything else its giver sends, said to be on its way and until when; while it is, the node asks no other
// (state_coming).
std::vector<int> BulkPulling::state_asked(NodeRequest &c)
{
	std::vector<int> can;
	for (int x : node.directory.holders(node.shard))
		if (x != node.id && x < node.lay.N)
			can.push_back(x);
	auto farther = [&](int x) {
		const PeerStatus *p = c.peers.of(x);
		return p && p->attempt == c.attempt && p->usable && (!c.state.held() || p->done > c.state.done());
	};
	const Holders h = ask_holders(c, std::move(can), c.id, [&](int x) { return farther(x) ? 1 : 0; }, c.recovery.tried(),
				      false, [](int) { return false; });
	if (h.added >= 0)
		c.recovery.tries(h.added);
	return h.ask;
}

// its next step's values are older than what the nodes that made them keep, by what this node knows
bool BulkPulling::behind(const NodeRequest &c) const
{
	return c.state.behind(c.top(node), KeptValues::keep_of(c.state.done() + 1, 1, c.shape.M(), node.set));
}

}	// namespace protocol
