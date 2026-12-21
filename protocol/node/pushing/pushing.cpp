// Pushing (pushing.h). The push feature: what a node computes is sent at once to the nodes that will need it, so that they
// do not have to pull. A hint, not a decision: two nodes that both push send the same bits twice; if none pushes, the
// value is pulled by name. Left out altogether, every request still completes, slower. A value larger than a datagram
// goes in pieces (pieces.h), with its parity after them; a value of one datagram has no parity, and comes twice
// (Settings::datagram_copies), from two nodes or, the giving shard having one in groups, twice from it.
//
// Who pushes what to whom is the tensor-parallel groups' (pushing_nodes.h, which tell how). Pushing to the late
// (pushed_late in the names of its counts) goes besides, where shown that the pushes are not arriving: to a node that
// pulls a value this node computed a while ago, having waited for it since before it should have come, for the next
// two poll periods; and to every taker when most of the value's takers are such.
#include "protocol/node/pushing/pushing.h"

#include <algorithm>
#include <memory>

#include "protocol/node/delivery/value_msgs.h"


namespace protocol {

// Whom this node pushes a value it made to, of the nodes that take it (takers): those the groups say it pushes
// to (grouped), then those a late pull showed it must push to (late, for two poll periods), or, most of the takers
// being among them, every taker
Pushing::Targets Pushing::targets(uint32_t request_id, const std::vector<int> &takers, std::vector<int> grouped)
{
	const uint64_t now = node.now();
	Targets p;
	p.to = std::move(grouped);
	p.grouped = p.to.size();
	std::vector<int> shown = late[request_id].pushed_to(takers, now);
	if (!takers.empty() && 2 * shown.size() > takers.size()) {
		counts.pushed_late_all++;
		shown = takers;
	}
	for (int x : shown)
		if (std::find(p.to.begin(), p.to.end(), x) == p.to.end())
			p.to.push_back(x);
	return p;
}

// What this node made, to the nodes that take it, as the groups say and to the late (targets), only to the nodes still
// alive (a node not heard from pulls what it lacks): an all-reduce's partial sum whole, or this node's slice of its
// sum, to the stage; the sum whole, to its shard's hot standbys; the head's partial sum of a stage before the last, to
// its stage's partner; what the stage hands on, to the nodes of this rank in the next stage; the last stage's input to
// the head, to each stage this shard is the partner of (route).
void Pushing::push(RequestDelivery &d, const ValueName &n, const Value &v)
{
	const NodeRequest &c = d.request;
	if (!node.set.pushing)
		return;
	const uint64_t now = node.now();
	const Route r = route(n, node.layout, node.shard);
	std::vector<int> takers;
	for (int32_t t : r.to)
		if (r.to_shard)
			takers.insert(takers.end(), node.directory.ready_on(t).begin(), node.directory.ready_on(t).end());
		else
			for (int k = 0; k < node.layout.P; k++)
				if (node.layout.shard(t, k) != node.shard)
					for (int x : node.directory.ready_on(node.layout.shard(t, k)))
						takers.push_back(x);
	TensorParallelGroups g(d, records_for_pushing(d.request.id()), node, link, &groups_memo[d.request.id()]);
	std::vector<int> grouped, times;
	for (int x : takers)
		if (const int k = g.sends(node.id, n, x); k > 0) {
			grouped.push_back(x);
			times.push_back(k);
		}
	const Targets how = targets(c.id(), takers, std::move(grouped));
	const MsgHeader h = value_msg_header(c, n, v, node, transport);
	std::vector<InTurn> in_turn;
	for (size_t i = 0; i < how.to.size(); i++)
		if (node.contacts.alive(how.to[i], now)) {
			const int again = i < how.grouped ? times[i] - 1 : 0;
			in_turn.push_back({ how.to[i], &h, v.data, again });
			for (int k = 0; k <= again; k++)
				count_push(i >= how.grouped, v.data->size());
		}
	if (in_turn.empty())
		return;
	send_in_turn(in_turn);
	for (const InTurn &i : in_turn)
		d.sent.push_went(n, v, i.to, transport.up.free_at(node.now()));
	d.sent.push_leaves(n, v, transport.up.free_at(node.now()));
}

// An all-reduce's partial sum in slices: each slice to the nodes of the adding stage's shard of its rank (this node's own
// rank's it adds itself, but at the handoff), as the groups say and to the late, all in turn
void Pushing::push_slices(RequestDelivery &d, uint32_t allreduce, int32_t step)
{
	const NodeRequest &c = d.request;
	if (!node.set.pushing)
		return;
	const uint64_t now = node.now();
	const ValueRoles r = node.roles();
	TensorParallelGroups gr(d, records_for_pushing(d.request.id()), node, link, &groups_memo[d.request.id()]);
	std::vector<MsgHeader> hs(node.layout.P);	// each slice's header; its bytes the kept slice's, sent in place
	std::vector<InTurn> to;
	std::vector<ValueName> of;	// each one's slice
	for (const ValueName &n : r.pushed_slices(r.partial_here(allreduce, step))) {
		const int s = ValueRoles::slice_rank(n);
		const std::vector<int> &takers = node.directory.ready_on(node.layout.shard(r.adding_stage(n), s));
		std::vector<int> grouped, times;
		for (int x : takers)
			if (const int t = gr.sends(node.id, n, x); t > 0) {
				grouped.push_back(x);
				times.push_back(t);
			}
		const Targets how = targets(c.id(), takers, std::move(grouped));
		const Value &v = c.values().at(n);
		hs[s] = value_msg_header(c, n, v, node, transport);
		for (size_t i = 0; i < how.to.size(); i++)
			if (node.contacts.alive(how.to[i], now)) {
				const int again = i < how.grouped ? times[i] - 1 : 0;
				to.push_back({ how.to[i], &hs[s], v.data, again });
				of.push_back(n);
				for (int t = 0; t <= again; t++)
					count_push(i >= how.grouped, v.data->size());
			}
	}
	send_in_turn(to);
	for (size_t i = 0; i < to.size(); i++) {
		const Value &v = c.values().at(of[i]);
		d.sent.push_went(of[i], v, to[i].to, transport.up.free_at(node.now()));
		d.sent.push_leaves(of[i], v, transport.up.free_at(node.now()));
	}
}

// A step's token: the last stage's nodes tell stage 0 (the next step's input), as the groups say; the first node of
// the pool of each shard of the last stage and of stage 0 tells the request's coordinators. To the late too (pushing).
// Only by a node ready on a shard: one off it (gone to another, or to a coordinator's role) holds the tokens it heard
// of, and pushes none.
std::vector<int> Pushing::push_token(RequestDelivery &d, int32_t step)
{
	const NodeRequest &c = d.request;
	const uint64_t now = node.now();
	const HeldToken *y = c.values().token(step);
	const int32_t q = node.ready ? node.shard : -1;
	if (!y || !node.set.pushing || q < 0)
		return {};
	TensorParallelGroups g(d, records_for_pushing(d.request.id()), node, link, &groups_memo[d.request.id()]);
	const ValueName t{ v_token, 0, 0, step };
	std::vector<int> takers, grouped, times;
	if (node.layout.last_stage(q) && node.layout.G > 1)
		for (int x : node.directory.ready_on(node.layout.shard(0, node.layout.rank(q)))) {
			takers.push_back(x);
			if (const int k = g.sends(node.id, t, x); k > 0) {
				grouped.push_back(x);
				times.push_back(k);
			}
		}
	if ((node.layout.last_stage(q) || node.layout.first_stage(q)) && y->token != no_token) {
		const std::vector<int> p = g.pool(q);
		for (int cl : c.heard.coordinators.heard_within(now, ms_ns(node.set.failure_timeout_ms))) {
			takers.push_back(cl);
			if (!p.empty() && p[0] == node.id)
				grouped.push_back(cl);
		}
	}
	const size_t to_stage0 = times.size();	// those first: the coordinators' are sent once
	const Targets how = targets(c.id(), takers, std::move(grouped));
	const Msg m = token_msg(c, step, *y, node, transport);
	std::vector<int> out, again;	// one datagram: no parity; its copies again after the rest (send_in_turn)
	for (size_t i = 0; i < how.to.size(); i++) {
		const int x = how.to[i];
		if (node.layout.is_node(x) && !node.contacts.alive(x, now))
			continue;
		count_push(i >= how.grouped, m.data.size());
		transport.to(x, Msg(m));
		out.push_back(x);
		for (int k = 1; i < to_stage0 && k < times[i]; k++)
			again.push_back(x);
	}
	for (int x : again) {
		count_push(false, m.data.size());
		transport.to(x, Msg(m));
	}
	return out;
}

void Pushing::count_push(bool late_alone, size_t bytes)
{
	counts.pushed++;
	counts.pushed_bytes += bytes;
	if (late_alone) {
		counts.pushed_late++;
		counts.pushed_late_bytes += bytes;
	}
}

// Values to several nodes (a value to its takers, the slices of a partial sum to theirs): the first piece to each of
// them first, then the second to each, and so on, then the parity of each in pieces (Settings::parity). A node takes
// its pieces of a round from one node each, and the round ends with the last datagram of all: in this order a run of
// datagrams lost on this node's link costs each taker at most one piece, which its parity makes up. The first piece
// of each in pieces says (in_turn_flag, aux: 1 + milliseconds) when all of it to that node (the rest, and its parity)
// will have left this node's link up: a node that waits for it knows it is in flight, behind what goes before it on
// this node's link, and does not take it for missing meanwhile: nothing else of this node's could tell it in time, as
// it would wait on the same link (Pull). To one node, its pieces one after another, then its parity. Last, the copies
// of a value of one datagram this node sends again (InTurn::again: its shard has fewer nodes in groups than
// datagram_copies): the run's other datagrams between the two, a burst of losses takes one of them only; its taker
// finds it missing only by what this node sends after the run (a node's datagrams to another keep their order), after
// the copy.
void Pushing::send_in_turn(const std::vector<InTurn> &to)
{
	const uint64_t now = node.now();
	const size_t max = std::max<size_t>((size_t)link.piece_max(), 1);
	std::vector<PieceRun> rs;
	rs.reserve(to.size());
	int most = 0;
	for (const InTurn &i : to) {
		rs.push_back(PieceRun::of(*i.h, i.data, max));
		most = std::max(most, rs.back().count());
	}
	// the parity to each, of a value in pieces: its bytes made once a value (the same pieces to every node)
	auto with_parity = [&](size_t i) { return node.set.parity && rs[i].count() > 1; };
	std::vector<std::pair<const std::vector<char> *, Bytes>> made;
	made.reserve(to.size());
	auto parity_run = [&](size_t i) {
		PieceRun p = rs[i];
		p.first = p.last = 0;
		p.with_parity = true;
		auto it = std::find_if(made.begin(), made.end(), [&](const auto &e) { return e.first == to[i].data.get(); });
		if (it == made.end())
			it = made.emplace(made.end(), to[i].data.get(), bytes_of(parity_bytes(*to[i].data, max)));
		p.parity = it->second;
		return p;
	};
	auto send_parities = [&] {
		for (size_t i = 0; i < to.size(); i++)
			if (with_parity(i))
				transport.send_run(to[i].to, parity_run(i));
	};
	auto send_again = [&] {	// a value of one datagram's copies this node sends besides the first
		for (size_t i = 0; i < to.size(); i++)
			for (int k = 0; rs[i].count() == 1 && k < to[i].again; k++)
				transport.send_run(to[i].to, rs[i]);
	};
	if (to.size() < 2) {
		for (size_t i = 0; i < to.size(); i++)
			transport.send_run(to[i].to, rs[i]);
		send_parities();
		send_again();
		return;
	}
	// when all of it to each will have left this node's link up, in the order sent
	auto datagram_bytes = [&](size_t i, int k) {	// of datagram k of value i
		const size_t s = to[i].data->size();
		return rs[i].count() == 1 ? s : std::min(max, s - (size_t)k * max);
	};
	uint64_t t = std::max(transport.up.free_at(node.now()), now);
	std::vector<uint64_t> until(to.size());
	for (int k = 0; k < most; k++)
		for (size_t i = 0; i < to.size(); i++)
			if (k < rs[i].count())
				until[i] = t += link.up_ns(datagram_bytes(i, k));
	for (size_t i = 0; i < to.size(); i++)
		if (with_parity(i))
			until[i] = t += link.up_ns(max + 2);
	for (int k = 0; k < most; k++)
		for (size_t i = 0; i < to.size(); i++)
			if (k < rs[i].count()) {
				PieceRun f = rs[i];
				f.first = k;
				f.last = k + 1;
				if (k == 0 && rs[i].count() > 1) {
					f.in_turn = true;
					f.in_turn_ms = (until[i] - now + 999999) / 1000000;
				}
				transport.send_run(to[i].to, f);
			}
	send_parities();
	send_again();
}

// Pushes::missed: what has not come of value t (a value waited for as pulled: PullTiming::pulled_as) is missing, by what
// came after it from the nodes that send it to this node: every node pieces of it came from, and every node that pushes
// it here by the groups (of one datagram, two: a copy from one may still come when another's is lost), made it and has
// passed it, none being the node it was last pulled from (its answer leaves when the pull comes), and one of them is
// known to have. That node (which has it), or -1. Passed: something it made after t came from it (made_by), or it said
// straight that it has t, none of it in flight from it (said_has): it says so only once its push of t here has left
// its link up, and its datagrams to this node keep their order, so what came of t came before its answer.
int Pushing::missed(uint32_t request_id, const ValueName &t) const
{
	const RequestDelivery &d = requests.at(request_id);
	const NodeRequest &c = d.request;
	const PiecePull *f = d.receiving.piece_pull(t);
	const int pulled = f ? f->node : -1;
	auto sent_all = [&](int x) { return x != pulled && (d.arrivals.passed(x, t, node.directory, node.roles()) || c.heard.answers.said_has(t, x)); };
	int by = -1;
	if (const IncomingValue *k = d.receiving.incoming_of(t)) {
		if (k->from.empty())
			return -1;
		for (const auto &[x, h] : k->from)
			if (!sent_all(x))
				return -1;
		by = k->from.begin()->first;
	}
	for (int x : pushed_by(request_id, t)) {
		if (!sent_all(x))
			return -1;
		if (by < 0)
			by = x;
	}
	return by;
}

std::vector<int> Pushing::pushed_by(uint32_t request_id, const ValueName &t) const
{
	if (!node.set.pushing)
		return {};
	const RequestDelivery &d = requests.at(request_id);
	return TensorParallelGroups(d, records_for_pushing(request_id), node, link, &groups_memo[request_id]).sources(t, node.id);
}

// Pushes::repair_coming: lost by what came after it of value t alone (k: what came of it, all from one node), its
// parity still to come from that node, which pushes it here (not in answer to a pull): that puts one piece together,
// and comes after the last; what is still missing once it came is pulled then. Waited for while it can be in flight:
// until missing_timeout_ms after a piece of the value last came, or after the time its sender said all of it would have
// left its link up (in turn). None with Settings::parity off.
bool Pushing::repair_coming(uint32_t request_id, const ValueName &t, const IncomingValue &k) const
{
	const RequestDelivery &d = requests.at(request_id);
	if (!node.set.pushing || !node.set.parity || !k.parity.empty() || k.from.size() != 1 ||
	    node.clock.reached(std::max(k.last, k.until) + ms_ns(node.set.missing_timeout_ms)))
		return false;
	const int x = k.from.begin()->first;
	const PiecePull *pf = d.receiving.piece_pull(t);
	return (!pf || pf->node != x) && TensorParallelGroups(d, records_for_pushing(d.request.id()), node, link, &groups_memo[d.request.id()]).pushes(x, t, node.id);
}

bool Pushing::busy(uint32_t request_id, int x) const
{
	const RequestDelivery &d = requests.at(request_id);
	return node.set.pushing && TensorParallelGroups(d, records_for_pushing(d.request.id()), node, link, &groups_memo[d.request.id()]).busy(x);
}

// Pushes::sum_comes: this node a hot standby, a node of its shard in a group pushes the sum here (pushing_nodes.h)
bool Pushing::sum_comes(uint32_t request_id, const ValueName &s) const
{
	const RequestDelivery &d = requests.at(request_id);
	return node.set.pushing && !TensorParallelGroups(d, records_for_pushing(d.request.id()), node, link, &groups_memo[d.request.id()]).sources(s, node.id).empty();
}

const RecordsForPushing &Pushing::records_for_pushing(uint32_t request_id) const
{
	static const RecordsForPushing none;
	auto it = records_for_pushing_.find(request_id);
	return it == records_for_pushing_.end() ? none : it->second;
}

void Pushing::tells(const RequestDelivery &d)
{
	RecordsForPushing &r = records_for_pushing_[d.request.id()];
	r.own = for_pushing_now(d, node);
	r.changes++;
}

void Pushing::request_over(uint32_t request_id)
{
	if (auto it = late.find(request_id); it != late.end())
		it->second.clear();
}

// The evidence for pushing to the late: a value this node made (born: when it had it, or its push left), pulled by node
// or coordinator src that had none of it, after it should have come by push (trip_ms, and its bytes at trip_mbit), src
// having waited for it since before then (waited_ms; -1 not said; of a value its takers wait for only once asked, the
// head's input, it says nothing: ValueRoles::waited_when_asked). Then the pushes do not reach src; this node pushes to
// it too for the next two poll periods, unless its own push went to src (sent_to; a token: by the groups, to a
// coordinator from the first of its shard's pool): pushing again would not reach it better. One that began to wait
// later (it came to the value after it was pushed, or did not take it then) shows nothing of the pushes.
void Pushing::pulled(uint32_t request_id, int src, const ValueName &n, int32_t waited_ms)
{
	const RequestDelivery &d = requests.at(request_id);
	const NodeRequest &c = d.request;
	const uint64_t now = node.now();
	const Value *v = n.kind == v_token ? nullptr : &c.values().at(n);
	const uint64_t born = v ? std::max(v->born, d.sent.of(n, *v).out()) : c.values().token(n.step)->born;
	const size_t bytes = v ? v->data->size() : sizeof(int32_t);	// a token: its 4 bytes
	if (node.roles().waited_when_asked(n))
		waited_ms = -1;
	const uint64_t due = born + ms_ns(node.set.trip_ms) + (uint64_t)((double)bytes * 8e3 / node.set.trip_mbit);
	auto token_pushed = [&] {
		TensorParallelGroups g(d, records_for_pushing(d.request.id()), node, link, &groups_memo[d.request.id()]);
		if (node.layout.is_node(src))
			return g.pushes(node.id, n, src);
		const std::vector<int> p = g.pool(node.ready ? node.shard : -1);
		return !p.empty() && p[0] == node.id;
	};
	if (now <= due || (v ? d.sent.of(n, *v).pushed_to(src) : token_pushed()))
		return;
	if (waited_ms >= 0 && now - std::min<uint64_t>(now, (uint64_t)waited_ms * 1000000) > due)
		return;
	counts.shown_late += late[c.id()].late(src, now, now + 2 * ms_ns(node.set.poll_ms));
}

// ---- Pushing to the late (LateReceivers)

std::vector<int> LateReceivers::pushed_to(const std::vector<int> &takers, uint64_t now) const
{
	std::vector<int> shown;
	for (const auto &[x, u] : push_to)
		if (now < u && std::find(takers.begin(), takers.end(), x) != takers.end())
			shown.push_back(x);
	return shown;
}

bool LateReceivers::late(int x, uint64_t now, uint64_t until)
{
	uint64_t &u = push_to[x];
	const bool fresh = now >= u;
	u = until;
	return fresh;
}

}	// namespace protocol
