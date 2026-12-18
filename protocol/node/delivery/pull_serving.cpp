// Serving pulls (pull_serving.h).
#include "protocol/node/delivery/pull_serving.h"

#include <algorithm>

#include "protocol/node/delivery/pushing_nodes.h"


namespace protocol {

// Pull, pulled: the value if this node has it, whoever pulls; else its record, with the names. Pulled partial sums of
// an all-reduce whose sum it has, it gives the sum, once. A value asked about (PullMode::ask) that is larger than a
// datagram, or asked only to say about (PullMode::say), is not given: the record says the node has it (name_have), and the
// node that asked pulls its pieces from one node. A value in flight to the node that pulls (it has not left this
// node's link yet) is not sent again: the record says so (name_in_flight). So of a checkpoint it has:
// it goes later (read off the loop, then behind what else this node sends: In flight). A value it makes and has not
// made yet, while in flight to it: the node that asked is told when it is made (promise).
void PullServing::pull_msg(NodeRequest &c, const Msg &m, const ReturnPath &from)
{
	PullMsg p;
	if (!decode(m, p))
		return;
	PullAnswer a{ from, m.h.src, (int32_t)p.waited_ms, {}, {}, transport.up.free_at() };
	for (const PullItem &w : p.items)
		answer_item(c, w, a);
	say_not(c, a);
}

// One thing pulled, w: given if this node has it, else said no to (with why, if it can say), or promised
void PullServing::answer_item(NodeRequest &c, const PullItem &w, PullAnswer &a)
{
	const ValueName &n = w.name;
	if (n.kind == v_token) {
		if (const HeldToken *y = c.values.token(n.step)) {
			if (y->mine)
				late(c, a.src, y->born, sizeof(int32_t), a.waited, pushes_to(c, node.id, n, a.src, node));	// a token: its 4 bytes
			answer(a, pushing.token_msg(c, n.step, *y), false);
			return;
		}
	} else if (n.kind == v_request) {
		if (c.shape.has_request()) {
			answer(a, request_msg(c), true);
			return;
		}
	} else if (ValueRoles::bulk(n)) {
		if (answer_bulk(c, w, a))
			return;
	} else if (answer_held(c, w, a))
		return;
	a.nots.push_back(n);
	if (c.computing.beyond(n, c.kv_cache, node.roles(), node.shard))
		a.nots.back().kind |= name_beyond;
	else if (w.how != PullMode::these)	// in flight to it: tells the node when it has made it
		promise(c, n, a.src, w.how == PullMode::ask);
}

// A checkpoint or a KV cache pulled, w: true if answered. A checkpoint it has goes later (read, then behind what else
// it sends): in flight, as a value not yet off its link up. So the node pulling it, which may not have heard of this
// node (it does not store the node's shard: it is not a neighbour), does not take it as failed nor that checkpoint for a
// lost value. Pieces asked by piece (a window, or those missing): they come, nothing said; but those asked again that wait
// here still (this node's link up is busy with what goes before them): said to be in flight, and for how long, so
// that the taker neither takes them for missing again nor this node as failed. So of a KV cache it gave: what is missing
// of it, from its bytes while it has them (give_kv_cache)
bool PullServing::answer_bulk(NodeRequest &c, const PullItem &w, PullAnswer &a)
{
	const ValueName &n = w.name;
	bool waiting = false;
	const MsgHeader h = transport.msg(MsgKind::checkpoint, c.id, c.attempt, c.coordinators.age(node.now())).h;	// a checkpoint's
	if (!(n.kind == v_checkpoint ? give_checkpoint(h, w, a.from, &waiting) : give_kv_cache(c, w, a.from, &waiting)))
		return false;
	if (w.how == PullMode::these && !waiting)
		return true;
	a.nots.push_back(n);
	a.nots.back().kind |= name_in_flight;
	a.until = std::max(a.until, given_until({ c.id, n, a.src }));
	return true;
}

// Any other value pulled, w, that this node keeps: true if answered. A partial sum whose all-reduce's sum this node has:
// wanted by piece, its pieces (the node that pulls has the rest of it), when this node has it still (its own: summed);
// wanted whole or asked about, the sum, once for all of the all-reduce's partial sums wanted
bool PullServing::answer_held(NodeRequest &c, const PullItem &w, PullAnswer &a)
{
	const ValueName &n = w.name;
	const std::optional<ValueName> sum = node.roles().sum_for(n);
	const bool by_sum = sum && (w.how != PullMode::these || !c.values.has(n)) && c.values.has(*sum);
	if (c.values.has(n) && !by_sum) {	// a slice of the sum: made here, this node's rank's
		give_value(c, w, n, n.kind != v_sum || !n.slice || n.slice == node.layout.rank(node.shard) + 1, a);
		return true;
	}
	if (!sum || !c.values.has(*sum))
		return false;
	const ValueName &s = *sum;
	if (a.sums.insert(s).second)
		give_value(c, w, s, n.at == node.shard, a);
	else if (const Value &v = c.values.at(s); n.at == node.shard && v.mine && w.how == PullMode::all)
		late(c, a.src, std::max(v.born, v.destinations.out()), v.data.size(), a.waited, pushing.sent_to(v, a.src));
	return true;
}

// The value vn this node has, as w wants it. Of one it made (made_here), pulled by a node that had none of it: evidence
// that its pushes miss that node, if it waited for it since before the value should have come (late). The head's input
// a node of another stage comes to only when its partial sum of the head is pulled from it: its pull is the evidence
void PullServing::give_value(NodeRequest &c, const PullItem &w, const ValueName &vn, bool made_here, PullAnswer &a)
{
	const Value &v = c.values.at(vn);
	const int src = a.src;
	ValueName said = w.name;
	const bool fits = v.data.size() <= (size_t)link.datagram_max;
	// its takers wait for it only once asked (the head's input): how long the puller waited says nothing of it
	const bool waited = !node.roles().waited_when_asked(vn);
	if (made_here && v.mine && (w.how == PullMode::all || (w.how == PullMode::ask && fits)))
		late(c, src, std::max(v.born, v.destinations.out()), v.data.size(), waited ? a.waited : -1, pushing.sent_to(v, src));
	if (pushing.in_flight(v, src))
		said.kind |= name_in_flight;
	else if ((w.how == PullMode::ask && !fits) || w.how == PullMode::say)
		said.kind |= name_have;
	else {
		counts.answered++;
		if (!node.layout.is_node(src)) {		// a coordinator's or a requester's: whole, reliably
			Msg m = pushing.value_msg(c, vn, v);
			counts.answered_bytes += m.data.size();
			transport.answer(a.from, std::move(m), true);
		} else {
			// in pieces: back through the node that passed the pull on (from.via), each piece passed on as a
			// datagram (relay_pieces); else straight to the node that pulled, and across a one-way fault
			// (relay_due: what goes straight may not arrive) through one other node too (relay_for). Straight,
			// its bytes read in place (send_run)
			const PullItem *these = w.how == PullMode::these && vn == w.name ? &w : nullptr;
			PieceRun run = PieceRun::of(pushing.value_header(c, vn, v), v.data, (size_t)link.datagram_max);
			run.w = these;
			size_t pieces = 0, bytes = 0;
			if (!a.from.straight() && node.set.relay) {
				const std::vector<Msg> ps = run.msgs();
				pieces = ps.size();
				bytes = transport.relay_pieces(a.from.via, src, ps);
			} else {
				if (transport.relay_due_to(src))
					if (const int r = transport.relay_for(src); r >= 0)
						transport.relay_pieces(r, src, run.msgs());
				bytes = transport.send_run(src, run, &pieces);
			}
			counts.answered_bytes += bytes;
			if (these) {
				counts.repaired += pieces;
				counts.repaired_bytes += bytes;
			} else if (ValueRoles::of_allreduce(vn))
				counts.partials_whole_bytes += bytes;
		}
		c.values.record_sent(vn, Destination::node(src), transport.up.free_at());
		return;
	}
	a.nots.push_back(said);
}

// A token or the request, given whole
void PullServing::answer(const PullAnswer &a, Msg &&m, bool reliable)
{
	counts.answered++;
	counts.answered_bytes += m.data.size();
	transport.answer(a.from, std::move(m), reliable);
}

// What was pulled and not given, said no to in one record, with the names and why (to a node: a coordinator asks again)
void PullServing::say_not(const NodeRequest &c, const PullAnswer &a)
{
	if (a.nots.empty() || !node.layout.is_node(a.src))
		return;
	const uint64_t now = node.now();
	counts.said_no += !a.nots.empty();
	Msg m = transport.msg(MsgKind::record, c.id, c.attempt, c.coordinators.age(now));
	encode(m, RecordMsg{ .why = rec_no,
			     .in_flight_ms = (int64_t)((a.until > now ? a.until - now : 0) / 1000000),	// name_in_flight: how long
			     .record = own.next_record(false),
			     .names = a.nots });
	transport.answer(a.from, std::move(m), false);
}

// the request as this node has it, with the generated tokens it has from the first on
Msg PullServing::request_msg(const NodeRequest &c) const
{
	const uint64_t now = node.now();
	Request r = c.shape.request();
	r.tokens = c.values.tokens_in_order(c.shape.M());
	Msg m = transport.msg(MsgKind::request, c.id, c.attempt, c.coordinators.age(now));
	m.data = pack_request(r);
	return m;
}

// A node asked about a value this node makes, before this node made it, while it is in flight to it (its KV cache
// able to progress, at the step before the one that makes it: computing that step or waiting for its input): told when it is
// made (fulfil_promises). So the node that asked learns of it when it is made, without asking again and again. A
// promise lapses when the KV cache goes (drop_kv_cache) or passes the step without it.
// The head's partial sum of a shard of another stage than the last is of no KV cache: promised by a node that is ready,
// whatever its KV cache, which then pulls the head's input (wanted); it lapses once the last stage has done the step
// (drop_head_values).
void PullServing::promise(NodeRequest &c, const ValueName &n, int src, bool ask)
{
	// what it promises, it makes: of no KV cache, its partial sums of the head on a stage before the last
	const ValueRoles r = node.roles();
	if (!node.layout.is_node(src) || !r.makes(node.shard, n))
		return;
	if (!r.goes_with_kv_cache(n) ? !node.ready
			   : !c.kv_cache.can_progress(node.ready, c.wait) || c.kv_cache.done() != n.step - 1 ||
				     c.computing.beyond(n, c.kv_cache, r, node.shard))
		return;
	c.values.promise(n, src, ask, c.kv_cache.done(), r);
}

// The evidence for pushing to the late: a value this node made (born: when it had it, or its push left), pulled by node
// or coordinator src that had none of it, after it should have come by push (trip_ms, and its bytes at trip_mbit), src
// having waited for it since before then (when it says how long: waited_ms, -1 not said). Then the pushes do not reach
// src; this node pushes to it too for the next two poll periods, unless its own push went to src (sent_to:
// pushing again would not reach it better). One that began to wait later (it came to the value after it was
// pushed, or did not take it then) shows nothing of the pushes.
void PullServing::late(NodeRequest &c, int src, uint64_t born, size_t bytes, int32_t waited_ms, bool sent_to)
{
	const uint64_t now = node.now();
	const uint64_t due = born + ms_ns(node.set.trip_ms) + (uint64_t)((double)bytes * 8e3 / node.set.trip_mbit);
	if (now <= due || sent_to)
		return;
	if (waited_ms >= 0 && now - std::min<uint64_t>(now, (uint64_t)waited_ms * 1000000) > due)
		return;
	counts.shown_late += c.late.late(src, now, now + 2 * ms_ns(node.set.poll_ms));
}

// A KV cache it gives to node x is in flight: x is told so, and until when it will have left this node's link up (aux: 1
// + the milliseconds, as a "no"'s name_in_flight), the way x's ask came
void PullServing::say_kv_cache_in_flight(const NodeRequest &c, const ReturnPath &asker, const ValueName &n)
{
	const uint64_t now = node.now();
	const uint64_t until = given_until({ c.id, n, asker.src });
	Msg a = transport.msg(MsgKind::kv_cache, c.id, c.attempt, c.coordinators.age(now));
	encode(a.h, BulkHeader{ n, (int64_t)((until > now ? until - now : 0) / 1000000) });
	transport.answer(asker, std::move(a), false);
}

// The rest of a KV cache it gave to node src (the pieces w wants: a window src asks, or those it misses), from its
// bytes while it has them, behind what else it sends, the way the pull came; asked whole, nothing while it is in
// flight to src; pieces asked that wait here still for src, not again (waiting). False: they are gone.
bool PullServing::give_kv_cache(const NodeRequest &c, const PullItem &w, const ReturnPath &from, bool *waiting)
{
	const uint64_t now = node.now();
	const int src = from.src;
	const ValueName &n = w.name;
	auto g = transport.up.bytes(c.id, n);
	if (!g)
		return false;
	if (w.how != PullMode::these && given_in_flight({ c.id, n, src }))
		return true;
	Msg a = transport.msg(MsgKind::kv_cache, c.id, c.attempt, c.coordinators.age(now));
	encode(a.h, BulkHeader{ n });
	counts.kv_caches_given_bytes += transport.send_given({ c.id, n, src }, from.via, a.h, *g, w.how == PullMode::these ? &w : nullptr, waiting);
	transport.pace();
	return true;
}

// A KV cache asked for, Z(q, i), the KV cache alone, packed once (data): in pieces behind everything else this node
// sends, to each node that asked, the way its ask came; each told at once that it is in flight, and until when. Packed
// again of the same step, it is the same bytes: its pieces make one with an earlier copy's of this node
void PullServing::give_snapshot(NodeRequest &c, std::vector<char> &&packed)
{
	const uint64_t now = node.now();
	const ValueName n{ v_kv_cache, 0, node.shard, c.kv_cache.done() };
	auto data = std::make_shared<const std::vector<char>>(std::move(packed));
	transport.up.hold_given(c.id, n, data);
	Msg m = transport.msg(MsgKind::kv_cache, c.id, c.attempt, c.coordinators.age(now));
	encode(m.h, BulkHeader{ n });
	for (const auto &[x, through] : c.transfer.asked_by()) {
		counts.kv_caches_given++;
		counts.kv_caches_given_bytes += transport.send_given({ c.id, n, x }, through, m.h, *data, nullptr);
		c.transfer.gave(x, n);
	}
	transport.pace();
	for (const auto &[x, through] : c.transfer.asked_by())
		say_kv_cache_in_flight(c, ReturnPath{ x, through }, n);
}

// A node of this node's shard asks for its KV cache (it is catching up: catching_up). Given if this node can progress
// and is farther on: a KV cache given to it and still of use is in flight, not given again (it is told so); else the
// snapshot is taken, and given to each node that asked once it is in (give_snapshot)
void PullServing::kv_cache_ask_msg(NodeRequest &c, const Msg &m, const ReturnPath &from)
{
	const uint64_t now = node.now();
	if (!node.set.kv_cache_transfer || !node.layout.is_node(m.h.src) || m.h.from != node.shard)	// not of this shard
		return;
	c.arrivals.kv_cache_asked_by(m.h.src, now);	// it is catching up (catching_up)
	const int32_t asker_done = kv_cache_ask(m).done;
	if (!c.kv_cache.can_progress(node.ready, c.wait) || c.kv_cache.done() <= asker_done)	// or it is as far as this node
		return;
	// A KV cache given to it and still of use is in flight: not given again, it is told so
	if (const ValueName *g = c.transfer.given_to(m.h.src);
	    g && g->step > asker_done && given_in_flight({ c.id, *g, m.h.src })) {
		say_kv_cache_in_flight(c, from, *g);
		return;
	}
	c.transfer.asked(m.h.src, from.via);
	if (!c.kv_cache.snapshot_pending() && !c.computing.on())
		chain.snapshot_begins(c);
}

// ---- a checkpoint given (In flight)

bool PullServing::given_in_flight(const BulkId &g) const
{
	const auto &[r, n, x] = g;
	auto rd = n.kind == v_checkpoint ? checkpoints.reading().find({ r, n.at, n.step }) : checkpoints.reading().end();
	if (rd != checkpoints.reading().end())
		for (const auto &[k, w] : rd->second.to)
			if (k.src == x)
				return true;
	return transport.up.in_flight(node.now(), g);
}

uint64_t PullServing::given_until(const BulkId &g) const
{
	const auto &[r, n, x] = g;
	return transport.up.until(node.now(), g, n.kind == v_checkpoint && checkpoints.reading().count({ r, n.at, n.step }));
}

bool PullServing::give_checkpoint(const MsgHeader &h, const PullItem &w, const ReturnPath &from, bool *waiting)
{
	const int src = from.src;
	const ValueName &n = w.name;
	if (!checkpoints.has(h.request_id, n.at, n.step))
		return false;
	if (w.how == PullMode::these || !given_in_flight({ h.request_id, n, src })) {
		PullItem all = w;
		if (all.how != PullMode::these)
			all.how = PullMode::all;
		if (auto g = transport.up.bytes(h.request_id, n)) {
			answer_checkpoint(h, n.at, n.step, from, *g, all, waiting);
			transport.pace();
		} else
			checkpoints.read_for(h.request_id, n.at, n.step, from, std::move(all));
	}
	return true;
}

void PullServing::answer_checkpoint(const MsgHeader &h, int32_t q, int32_t step, const ReturnPath &asker, const std::vector<char> &data,
				    const PullItem &w, bool *waiting)
{
	MsgHeader a = h;
	encode(a, BulkHeader{ ValueName{ v_checkpoint, 0, q, step } });
	const size_t bytes = transport.send_given({ h.request_id, ValueName{ v_checkpoint, 0, q, step }, asker.src }, asker.via, a, data,
						  w.how == PullMode::these ? &w : nullptr, waiting);
	counts.checkpoints_answered++;
	counts.checkpoints_answered_bytes += bytes;
}

}	// namespace protocol
