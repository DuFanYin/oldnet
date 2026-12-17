// Serving pulls (pull_serving.h).
#include "protocol/node/pull_serving.h"

#include <algorithm>

#include "protocol/node/pushers.h"

using namespace base;

namespace protocol {

// Pull, pulled: the value if this node has it, whoever pulls; else its record, with the names. Pulled partial sums of
// an all-reduce whose sum it has, it gives the sum, once. A value asked about (WANT_ASK) that is larger than a
// datagram, or asked only to say about (WANT_SAY), is not given: the record says the node has it (NAME_HAVE), and the
// node that asked pulls its pieces from one node. A value on its way to the node that pulls (it has not left this
// node's link yet) is not sent again: the record says so (NAME_COMING). So of a checkpoint it has:
// it goes later (read off the loop, then behind what else this node sends: On its way). A value it makes and has not
// made yet, while on its way to it: the node that asked is told when it is made (promise).
void PullServing::pull_msg(NodeRequest &c, const Msg &m, const ReturnPath &from)
{
	std::vector<PullItem> wants;
	if (!unpack_wants(m.data, wants))
		return;
	PullAnswer a{ from, m.h.src, waited_ms(m.h), {}, {}, transport.up.free_at() };
	for (const PullItem &w : wants)
		answer_item(c, w, a);
	say_not(c, a);
}

// One thing pulled, w: given if this node has it, else said no to (with why, if it can say), or promised
void PullServing::answer_item(NodeRequest &c, const PullItem &w, PullAnswer &a)
{
	const ValueName &n = w.name;
	if (n.kind == V_TOKEN) {
		if (const KeptToken *y = c.kept.token(n.step)) {
			if (y->mine)
				late(c, a.src, y->born, sizeof(int32_t), a.waited, pushes_to(c, node.id, n, a.src, node));	// a token: its 4 bytes
			answer(a, pushing.token_msg(c, n.step, *y), false);
			return;
		}
	} else if (n.kind == V_REQ) {
		if (c.shape.has_request()) {
			answer(a, request_msg(c), true);
			return;
		}
	} else if (ValueRoles::bulk(n)) {
		if (answer_bulk(c, w, a))
			return;
	} else if (answer_kept(c, w, a))
		return;
	a.nots.push_back(n);
	if (c.computing.beyond(n, c.state, node.roles(), node.shard))
		a.nots.back().kind |= NAME_BEYOND;
	else if (w.how != WANT_THESE)	// on its way to it: tells the node when it has made it
		promise(c, n, a.src, w.how == WANT_ASK);
}

// A checkpoint or a whole state pulled, w: true if answered. A checkpoint it has goes later (read, then behind what else
// it sends): on its way, as a value not yet off its link up. So the node pulling it, which may not have heard of this
// node (it does not store the node's shard: it is not a neighbour), does not take it for gone nor that checkpoint for a
// dead end. Pieces asked by piece (a window, or those lost): they come, nothing said; but those asked again that wait
// here still (this node's link up is busy with what goes before them): said to be on their way, and for how long, so
// that the taker neither takes them for lost again nor this node for gone. So of a whole state it gave: what is missing
// of it, from its bytes while it has them (give_state)
bool PullServing::answer_bulk(NodeRequest &c, const PullItem &w, PullAnswer &a)
{
	const ValueName &n = w.name;
	bool waiting = false;
	const MsgHeader h = transport.msg(K_CHECKPOINT, c.id, c.attempt, c.clients.age(node.now())).h;	// a checkpoint's
	if (!(n.kind == V_CHECKPOINT ? checkpoints.give(h, w, a.from, &waiting) : give_state(c, w, a.from, &waiting)))
		return false;
	if (w.how == WANT_THESE && !waiting)
		return true;
	a.nots.push_back(n);
	a.nots.back().kind |= NAME_COMING;
	a.until = std::max(a.until, checkpoints.given_until({ c.id, n, a.src }));
	return true;
}

// Any other value pulled, w, that this node keeps: true if answered. A partial sum whose all-reduce's sum this node has:
// wanted by piece, its pieces (the node that pulls has the rest of it), when this node has it still (its own: summed);
// wanted whole or asked about, the sum, once for all of the all-reduce's partial sums wanted
bool PullServing::answer_kept(NodeRequest &c, const PullItem &w, PullAnswer &a)
{
	const ValueName &n = w.name;
	const bool partial = n.kind == V_PARTIAL && n.at >= 0 && n.at < node.lay.S;
	const ValueName s = partial ? node.roles().sum_of(n) : n;
	const bool by_sum = partial && (w.how != WANT_THESE || !c.kept.has(n)) && c.kept.has(s);
	if (c.kept.has(n) && !by_sum) {	// a slice of the sum: made here, this node's rank's
		give_value(c, w, n, n.kind != V_SUM || !n.slice || n.slice == node.lay.rank(node.shard) + 1, a);
		return true;
	}
	if (!partial || !c.kept.has(s))
		return false;
	if (a.sums.insert(s).second)
		give_value(c, w, s, n.at == node.shard, a);
	else if (const Value &v = c.kept.at(s); n.at == node.shard && v.mine && w.how == WANT_ALL)
		late(c, a.src, std::max(v.born, v.dest.out()), v.data.size(), a.waited, pushing.sent_there(v, a.src));
	return true;
}

// The value vn this node has, as w wants it. Of one it made (made_here), pulled by a node that had none of it: evidence
// that its pushes miss that node, if it waited for it since before the value should have come (late). The head's input
// a node of another stage comes to only when its partial sum of the head is pulled from it: its pull is the evidence
void PullServing::give_value(NodeRequest &c, const PullItem &w, const ValueName &vn, bool made_here, PullAnswer &a)
{
	const Value &v = c.kept.at(vn);
	const int src = a.src;
	ValueName said = w.name;
	const bool fits = v.data.size() <= (size_t)link.datagram_max;
	const bool head_in = vn.kind == V_HIDDEN && vn.at == node.lay.G - 1 && node.lay.last_stage(node.shard);
	if (made_here && v.mine && (w.how == WANT_ALL || (w.how == WANT_ASK && fits)))
		late(c, src, std::max(v.born, v.dest.out()), v.data.size(), head_in ? -1 : a.waited, pushing.sent_there(v, src));
	if (pushing.in_flight(v, src))
		said.kind |= NAME_COMING;
	else if ((w.how == WANT_ASK && !fits) || w.how == WANT_SAY)
		said.kind |= NAME_HAVE;
	else {
		counts.answered++;
		if (!node.lay.is_node(src)) {		// a client's or a requester's: whole, reliably
			Msg m = pushing.value_msg(c, vn, v);
			counts.answered_bytes += m.data.size();
			transport.answer(a.from, std::move(m), true);
		} else {
			// in pieces: back through the node that passed the pull on (from.via), each piece passed on as a
			// datagram (relay_pieces); else straight to the node that pulled, and across a one-way fault
			// (relay_due: what goes straight may not arrive) through one other node too (relay_for). Straight,
			// its bytes read in place (send_run)
			const PullItem *these = w.how == WANT_THESE && vn == w.name ? &w : nullptr;
			PieceRun run = PieceRun::of(pushing.value_header(c, vn, v), v.data, (size_t)link.datagram_max);
			run.w = these;
			size_t pieces = 0, bytes = 0;
			if (!a.from.straight() && node.set.relay) {
				const std::vector<Msg> ps = run.msgs();
				pieces = ps.size();
				bytes = transport.relay_pieces(a.from.via, src, ps);
			} else {
				if (node.set.direct_both_ways && transport.relay_due_to(src))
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
		c.kept.gone_to(vn, Dest::node(src), transport.up.free_at());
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

// What was pulled and not given, said no to in one record, with the names and why (to a node: a client asks again)
void PullServing::say_not(const NodeRequest &c, const PullAnswer &a)
{
	if (a.nots.empty() || !node.lay.is_node(a.src))
		return;
	const uint64_t now = node.now();
	counts.said_no += !a.nots.empty();
	Msg m = transport.msg(K_RECORD, c.id, c.attempt, c.clients.age(now));
	set_why(m.h, REC_NO);
	set_coming(m.h, (a.until > now ? a.until - now : 0) / 1000000);	// NAME_COMING: how long
	m.data = pack_record(own.next_record(false), a.nots);
	transport.answer(a.from, std::move(m), false);
}

// the request as this node has it, with the generated tokens it has from the first on
Msg PullServing::request_msg(const NodeRequest &c) const
{
	const uint64_t now = node.now();
	Request r = c.shape.request();
	r.tokens = c.tokens_in_order();
	Msg m = transport.msg(K_REQUEST, c.id, c.attempt, c.clients.age(now));
	m.data = pack_request(r);
	return m;
}

// A node asked about a value this node makes, before this node made it, while it is on its way to it (its state
// usable, at the step before the one that makes it: computing that step or waiting for its input): told when it is
// made (keep_promises). So the node that asked learns of it when it is made, without asking again and again. A
// promise lapses when the state goes (drop_state) or passes the step without it.
// The head's partial sum of a shard of another stage than the last is of no state: promised by a node that is ready,
// whatever its state, which then pulls the head's input (wanted); it lapses once the last stage has done the step
// (trim_heads).
void PullServing::promise(NodeRequest &c, const ValueName &n, int src, bool ask)
{
	// what it promises, it makes: of no state, its partial sums of the head on a stage before the last
	const ValueRoles r = node.roles();
	if (!node.lay.is_node(src) || !r.makes(node.shard, n))
		return;
	if (!r.of_state(n) ? !node.ready
			   : !c.state.usable(node.ready, c.wait) || c.state.done() != n.step - 1 ||
				     c.computing.beyond(n, c.state, r, node.shard))
		return;
	c.promises.promise(n, src, ask, c.state.done(), r);
}

// The evidence for pushing to the late: a value this node made (born: when it had it, or its push left), pulled by node
// or client src that had none of it, after it should have come by push (trip_ms, and its bytes at trip_mbit), src
// having waited for it since before then (when it says how long: waited_ms, -1 not said). Then the pushes do not reach
// src; this node pushes to it too for the next two poll periods, unless its own push went to src (sent_there:
// pushing again would not reach it better). One that began to wait later (it came to the value after it was
// pushed, or did not take it then) shows nothing of the pushes.
void PullServing::late(NodeRequest &c, int src, uint64_t born, size_t bytes, int32_t waited_ms, bool sent_there)
{
	const uint64_t now = node.now();
	const uint64_t due = born + ms_ns(node.set.trip_ms) + (uint64_t)((double)bytes * 8e3 / node.set.trip_mbit);
	if (now <= due || sent_there)
		return;
	if (waited_ms >= 0 && now - std::min<uint64_t>(now, (uint64_t)waited_ms * 1000000) > due)
		return;
	counts.shown_late += c.late.late(src, now, now + 2 * ms_ns(node.set.poll_ms));
}

// A state it gives to node x is on its way: x is told so, and until when it will have left this node's link up (aux: 1
// + the milliseconds, as a "no"'s NAME_COMING), the way x's ask came
void PullServing::say_state_coming(const NodeRequest &c, const ReturnPath &asker, const ValueName &n)
{
	const uint64_t now = node.now();
	const uint64_t until = checkpoints.given_until({ c.id, n, asker.src });
	Msg a = transport.msg(K_STATE, c.id, c.attempt, c.clients.age(now));
	set_name(a.h, n);
	set_coming(a.h, (until > now ? until - now : 0) / 1000000);
	transport.answer(asker, std::move(a), false);
}

// The rest of a whole state it gave to node src (the pieces w wants: a window src asks, or those it lost), from its
// bytes while it has them, behind what else it sends, the way the pull came; asked whole, nothing while it is on its
// way to src; pieces asked that wait here still for src, not again (waiting). False: they are gone.
bool PullServing::give_state(const NodeRequest &c, const PullItem &w, const ReturnPath &from, bool *waiting)
{
	const uint64_t now = node.now();
	const int src = from.src;
	const ValueName &n = w.name;
	auto g = transport.up.bytes(c.id, n);
	if (!g)
		return false;
	if (w.how != WANT_THESE && checkpoints.given_coming({ c.id, n, src }))
		return true;
	Msg a = transport.msg(K_STATE, c.id, c.attempt, c.clients.age(now));
	set_name(a.h, n);
	counts.states_given_bytes += transport.send_given({ c.id, n, src }, from.via, a.h, *g, w.how == WANT_THESE ? &w : nullptr, waiting);
	transport.pace();
	return true;
}

// A whole state asked for, Z(q, i) with every token it has and the values it made (transfer_values), packed once
// (data): in pieces behind everything else this node sends, to each node that asked, the way its ask came; each told at
// once that it is on its way, and until when. A copy of its own (ValueName::copy): what the node has by now may differ
// from what an earlier copy of the step carries (the tokens and the head's rows it has made since), and a node that
// asked for that one may still be putting it together. Its number is one none of this step's copies whose bytes are
// still here has; one whose bytes are gone is no longer given, and its pieces go at its takers when nothing more of them
// comes (BulkPulling::review_pieces) long before 256 more copies are packed (Uplink::next_copy)
void PullServing::give_snapshot(NodeRequest &c, std::vector<char> &&packed)
{
	const uint64_t now = node.now();
	const ValueName n = transport.up.next_copy(c.id, ValueName{ V_STATE, 0, node.shard, c.state.done() });
	auto data = std::make_shared<const std::vector<char>>(std::move(packed));
	transport.up.keep(c.id, n, data);
	Msg m = transport.msg(K_STATE, c.id, c.attempt, c.clients.age(now));
	set_name(m.h, n);
	for (const auto &[x, through] : c.transfer.asked_by()) {
		counts.states_given++;
		counts.states_given_bytes += transport.send_given({ c.id, n, x }, through, m.h, *data, nullptr);
		c.transfer.gave(x, n);
	}
	transport.pace();
	for (const auto &[x, through] : c.transfer.asked_by())
		say_state_coming(c, ReturnPath{ x, through }, n);
}

}	// namespace protocol
