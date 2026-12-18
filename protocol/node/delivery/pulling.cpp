// Pulling (pulling.h): a node lacking a value it waits for pulls it by name (docs/protocol.md, "Pulling a missing
// value"). Whom from, by the evidence of who has it: what came straight from its maker, the records, the answers to
// pulls. Its pieces from one node at a time in the one order (order.h), those lost by a bitmap; of what has not come,
// one node asked to send it and the others only to say whether they have it; every node that can have it, once none
// of its makers gives hope; a dead end, said in the record so that the client recomputes. A checkpoint it waits for is
// asked of its holders, and its pieces pulled, as what is of a whole state's size is (BulkPulling). When each is
// pulled, by the evidence of where it is, is PullTiming's (pull_timing.cpp).
#include "protocol/node/delivery/pulling.h"

#include <algorithm>

#include "protocol/node/values/dead_end.h"
#include "protocol/node/delivery/node_request.h"
#include "protocol/node/delivery/pushers.h"
#include "protocol/order.h"
#include "protocol/relay.h"

using namespace base;

namespace protocol {

// Whom to pull a value from. First: the nodes that make it on the shard it comes to this node from (sender; the
// head's input, its stage's partner), the nodes of this node's own shard, a token's clients. Wide: every node of the
// stage that makes it and of the stage that takes it (of the head's partial sum of a shard of another stage, the
// nodes of that shard; of its input, every node of the last stage: they make the same bits), and every node whose
// record says it keeps values it made on the stage that makes it (on a shard it left too, until the window lets
// them go).
std::vector<int> Pulling::targets(const NodeRequest &c, const ValueName &n, bool wide) const
{
	const uint64_t now = node.now();
	if (n.kind == V_CHECKPOINT)	// the holders, first or wide
		return c.recovery.holders(n, node, attempt_start(c.attempt));
	const ValueRoles::Sources from = node.roles().sources(n, wide);
	std::vector<int> out;
	auto add = [&](const std::vector<int> &v) { out.insert(out.end(), v.begin(), v.end()); };
	for (int32_t g : from.stages)
		add(node.directory.stage_holders(g));
	for (int32_t q : from.shards)
		add(node.directory.holders(q));
	if (from.clients)
		for (int cl : c.clients.heard_within(now, ms_ns(node.set.gone_ms)))
			out.push_back(cl);
	if (wide && node.roles().may_dead_end(n))
		for (const auto &[x, p] : c.peers.all())
			if (std::binary_search(p.kept_stages.begin(), p.kept_stages.end(), node.roles().made_stage(n)))
				out.push_back(x);
	std::sort(out.begin(), out.end());
	out.erase(std::unique(out.begin(), out.end()), out.end());
	return out;
}

// A value is at a dead end (dead_end; a checkpoint, checkpoint_dead_end: dead_end.h), by the answers of the
// nodes that can have it (targets) that are there. A partial sum waited for whole and as its slice of this node's
// rank (a node with no state, which cannot tell whether its all-reduce goes in slices: first_step_missing)
// is at one only if both are: of the two, the one the all-reduce does not go as is never held.
bool Pulling::dead_end(const NodeRequest &c, const ValueName &n) const
{
	if (!value_dead_end(c, n))
		return false;
	const ValueName other = node.roles().other_form(n);
	return other == n || !c.wait.waits_for(other) || value_dead_end(c, other);
}

bool Pulling::value_dead_end(const NodeRequest &c, const ValueName &n) const
{
	const uint64_t now = node.now();
	std::vector<int> v = targets(c, n, true);	// of a checkpoint, its holders
	std::erase_if(v, [&](int x) { return !node.lay.is_node(x) || !node.contacts.there(x, now); });
	if (n.kind == V_CHECKPOINT)	// every holder that is there has said it has not
		return checkpoint_dead_end(n, v, c.values);
	return protocol::dead_end(n, v, node.directory, node.roles(), c.values);
}

// Pull: value n, or a piece of it, came from node m.h.src, and is of what this shard takes: what its coming shows. Of
// its all-reduce (or of it alone) something came now (still_coming); a pull of it, or of its all-reduce, answered, as
// long as the answer took (answer_time); how far the sender is in that step, by its all-reduces done (made); what it
// has made before it, of what came straight (made_by_in)
void Pulling::value_came(NodeRequest &c, const ValueName &n, const Msg &m, const ReturnPath &from)
{
	const uint64_t now = node.now();
	const ValueRoles r = node.roles();
	const ValueName grp = r.group(n);
	c.values.came_of(grp, now);
	// a value pulled from that node or asked for from it, or its all-reduce's sum: its answer, as long as it took
	if (c.asked.pulled(m.h.src) && c.values.answers_ask(grp, m.h.src, r))
		c.asked.answered_by_value(m.h.src, now);
	// how far the sender is in that step: those all-reduces' values are made
	if (const int done = value_header(m.h).allreduces_done; n.kind != V_HIDDEN && done > 0)
		c.arrivals.allreduces_told(n.step, done);
	if (from.straight())
		made_by_in(c, m.h.src, n, m);
}

// Value n of node x's making came from x straight (not passed on by another node: another path, in no order with
// x's own datagrams), with x's progress in its step (its all-reduces done, those of a partial sum or a slice of the
// sum not sent in turn): x has made every value before it in the making order, and pushed them when it made them.
// One node's datagrams to another keep their order on the way, so what of those x pushed to this node has come or
// is lost (sender_passed): it is pulled now, the link quiet or not. An answer leaves when the pull comes, not when the
// value is made: of that, this says nothing.
void Pulling::made_by_in(NodeRequest &c, int x, const ValueName &n, const Msg &m)
{
	const ValueRoles r = node.roles();
	if (!node.lay.is_node(x) || !r.makes(node.directory[x].shard, n))
		return;
	int64_t o = r.order(n);
	if (o < 0)
		return;
	if (const int done = value_header(m.h).allreduces_done; n.kind != V_HIDDEN && done > 0)
		o = std::max(o, ((int64_t)n.step << 10) | ((int64_t)done << 1));
	const std::optional<int64_t> was = c.arrivals.made_by(x, o);
	if (!was)
		return;
	const int64_t before = *was;
	auto now_passed = [&](const ValueName &t) {
		const int64_t k = r.order(t);
		return k >= before && k < o && timing.sender_passed(c, t) >= 0;
	};
	bool any = false;
	for (const ValueName &b : c.wait.values())
		any = any || now_passed(PullTiming::pulled_as(b, c.values, r));
	for (const auto &[t, k] : c.values.all_coming())
		any = any || now_passed(t);
	if (any)
		pull_pieces(c);
}

// The values waited for of which nothing came, and that no node said it has: asked about (WANT_ASK), from the
// nodes asked first that can have them, or from everyone (wide). So is a value partly in that every node that can have
// it was pulled from by piece, none of it coming (pull_pieces' round): their answers, not the pulls, show whether it
// is at a dead end (round), as of a value of which nothing came. A value that fits a datagram comes in answer; of a
// larger one the answers say who has it, and its pieces are pulled from one (pull_pieces). Asked when nothing of
// what this node waits for, nor of the all-reduce it waits in, has come for quiet_ms (ValueWait::still_coming), once
// known to be made or after its wait (ValueWait::wait_of); each node by its answers (AskedPeers::ask_due); those asked
// before everything waited for came to be known made, again as soon as they have answered. A value a node said it has
// is not asked about: its pieces are pulled (pull_pieces). Of the nodes asked about a value, one is asked for it
// (WANT_ASK), the others only to say (WANT_SAY).
void Pulling::ask(NodeRequest &c)
{
	if (c.wait.values().empty() || timing.still_coming(c))
		return;
	if (!c.asked.asked_made() && timing.all_made(c)) {
		c.asked.asked_as_made();
		counts.pulls_at_once++;
		c.asked.all_known_made();
	}
	std::map<int, std::vector<PullItem>> by;
	std::map<ValueName, std::vector<int>> due;	// a value's nodes due (an all-reduce's partial sums as one: their group)
	whom_to_ask(c, by, due);
	for (auto &[grp, xs] : due)
		ask_one(c, grp, xs, by);
	send_pulls(c, by, false);
	if (!by.empty())
		c.asked.asked_wide(node.now());
}

// The values to ask about, of each node due (by), and of each value the nodes due (due: an all-reduce's partial sums
// as one, their group); asked as each one's PullStage says (stage_of)
void Pulling::whom_to_ask(NodeRequest &c, std::map<int, std::vector<PullItem>> &by, std::map<ValueName, std::vector<int>> &due)
{
	const ValueRoles r = node.roles();
	for (const ValueName &n : c.wait.values()) {
		const PullStage stage = timing.stage_of(c, n);
		if (stage != PullStage::ASK && stage != PullStage::ROUND)	// on its way, its push waited for, or pull_pieces'
			continue;
		const bool value = ValueRoles::of_stage_step(n);
		PullItem w;
		w.name = n;
		for (int x : n.kind == V_CHECKPOINT ? bulk.checkpoint_asked(c, n) : targets(c, n, c.asked.wide() || n.kind == V_REQ))
			if (c.asked.ask_due(x, node.clock, node.set)) {
				by[x].push_back(w);
				if (value)
					due[r.group(n)].push_back(x);
			}
	}
}

// A value is asked for from one node (WANT_ASK; it gives it if it fits a datagram), the first of ask_order of
// those due that answered their question before (else of all those due), unless the node last asked for it is
// waited for (AskedPeers::asked_for); the others only say (WANT_SAY): so one node gives it, not each one asked.
// Those that have it by evidence first. grp: the value (an all-reduce's partial sums: their group); xs: its nodes due
void Pulling::ask_one(NodeRequest &c, const ValueName &grp, std::vector<int> &xs, std::map<int, std::vector<PullItem>> &by)
{
	const ValueRoles r = node.roles();
	auto has = [&](int x) {
		int h = 0;
		for (const ValueName &n : c.wait.values())
			if (r.group(n) == grp) {
				if (const PullReply a = c.values.reply(n, x); a == HAS || a == COMING)
					h = 2;
				if (c.peers.has(x, n, c.attempt, node.directory, r, node.lay))
					h = std::max(h, 1);
			}
		return h;
	};
	int one = -1;
	if (!c.asked.asked_for(grp, node.clock, node.set, c.values)) {
		std::sort(xs.begin(), xs.end());
		xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
		std::vector<int> answering;	// due now, not because their answer is overdue
		for (int x : xs)
			if (!c.asked.pulled(x))
				answering.push_back(x);
		one = node.ask_order(answering.empty() ? std::move(xs) : std::move(answering), name_key(grp), has,
				[&](int x) { return pushes_here(c, x, ValueRoles::output(grp), node); }).front();
		c.values.ask_for(grp, one);
	}
	for (auto &[x, wants] : by)
		for (PullItem &w : wants)
			if (r.group(w.name) == grp && x != one)
				w.how = WANT_SAY;
}

// The pulls, one to each node (by), each saying how long this node has waited for what it waits for (aux). What an ask
// asks is counted here; the pieces pulled were counted as they were chosen (pieces_pull)
void Pulling::send_pulls(NodeRequest &c, const std::map<int, std::vector<PullItem>> &by, bool pieces)
{
	const uint64_t now = node.now();
	const uint64_t waited = (now - c.wait.began()) / 1000000;
	for (const auto &[x, wants] : by) {
		if (!pieces)
			for (const PullItem &w : wants) {
				counts.pulled_partials += ValueRoles::of_allreduce(w.name);
				counts.pulled_inputs += w.name.kind == V_HIDDEN;
				counts.pulled_tokens += w.name.kind == V_TOKEN;
				counts.asked++;
				counts.asked_say += w.how == WANT_SAY;
			}
		counts.pulls++;
		Msg m = transport.msg(K_PULL, c.id, c.attempt, c.clients.age(now));
		encode(m, PullMsg{ (int64_t)waited, wants });
		if (pieces)
			c.asked.pulled_now(x, now);
		else
			c.asked.asked_now(x, now);
		transport.ask_to(x, std::move(m));
	}
}

// Pull: node src, on shard q, answered a pull of this node's without the values (REC_NO, with its record: usable,
// whether its state is usable) and said what its "no" means, name by name: it makes such values and is beyond this one,
// or has no usable state, or neither (it has not got there, or it only takes the value as input too). A node that has
// the value and does not give it now says so: it has it (the pieces are pulled from one node that has it), or it is on
// its way from it (aux: 1 + the milliseconds it is on its way from there at most).
void Pulling::answer_in(NodeRequest &c, const ReturnPath &from, int32_t q, bool usable, const std::vector<ValueName> &names, int32_t coming)
{
	const uint64_t now = node.now();
	const int src = from.src;
	c.asked.answered(src, now);
	for (ValueName n : names) {
		const uint8_t bits = n.kind;
		n.kind &= (uint8_t)~(NAME_BEYOND | NAME_HAVE | NAME_COMING);
		// a checkpoint or a whole state coming in pieces is pulled by piece when not waited for too
		// (BulkPulling::ask_pieces)
		if (!c.wait.waits_for(n) && !(ValueRoles::bulk(n) && c.values.coming(n)))
			continue;
		PullReply a = NOT_YET;
		uint64_t until = 0;
		if (bits & NAME_COMING) {	// coming: the milliseconds it is on its way from there at most (-1: not said)
			a = COMING;
			until = now + (uint64_t)std::max(coming, 0) * 1000000 + ms_ns(node.set.quiet_ms);
			// On its way: of what comes in pieces from that node, the pieces asked wait on its link up (node_states.cpp)
			if (ValueRoles::bulk(n))
				c.values.giver_told(n, src, until);
		}
		else if (bits & NAME_HAVE)
			a = HAS;
		else if (node.roles().makes(q, n))
			a = (bits & NAME_BEYOND) ? PASSED : !usable ? NO_HOPE : NOT_YET;
		if (c.values.answer(n, src, a, from.straight(), until))
			c.asked.answers_changed(now);
	}
	// a value waited for that a node says it has, and every answer to this node's pulls in: its pieces are pulled
	// now (pull_pieces), not at the next tick. Not before: one may say that it is on its way (its push), and a copy
	// pulled meanwhile would come twice. Nor when the nodes that push it here have all passed it (sender_passed, a
	// pusher's HAS among the evidence): none of it is on its way, whatever the others answer (a node gone never
	// does). An answer missing otherwise (lost, or its node gone): at the tick, as before
	bool has = false, passed_all = false;
	for (const ValueName &n : c.wait.values()) {
		if (!c.values.one_has(n))
			continue;
		has = true;
		passed_all = passed_all || timing.sender_passed(c, PullTiming::pulled_as(n, c.values, node.roles())) >= 0;
	}
	if (has && (c.asked.none_pulled() || passed_all))
		pull_pieces(c);
}

// Pull, every tick, once what it waits for is looked at (Node::wait_for): when the nodes asked first give no hope,
// everyone who can have it is asked; a dead end found; what is missing pulled
void Pulling::round(NodeRequest &c)
{
	const uint64_t now = node.now();
	if (c.wait.values().empty()) {
		pull_pieces(c);		// what is lost of the values coming ahead
		return;
	}
	const uint64_t wait = PullTiming::wait_of(c.wait.values()[0], node.set);
	// The nodes that make a value on the shard it comes from are asked first. When none of them gives hope (it is not
	// there, its record says the value will not come from it, or it is silent: asked again and overdue still,
	// it is not relied on, though not taken as gone), everyone who can have it is asked. A maker cut off or
	// gone in the middle of its push holds the value back no longer than two of its answers' times: the nodes
	// that took the value from it before give it.
	if (!c.asked.wide() && node.clock.reached(c.wait.began() + wait))
		for (const ValueName &n : c.wait.values()) {
			if (n.kind == V_REQ)
				continue;
			bool hope = false;
			for (int x : targets(c, n, false)) {
				if (!node.lay.is_node(x) || !node.contacts.there(x, now) || !node.roles().makes(node.directory[x].shard, n) || c.asked.silent(x, node.clock, node.set))
					continue;
				const PullReply a = c.values.reply(n, x);
				const bool gave_up = a == PASSED || a == NO_HOPE;
				hope = hope || !gave_up;
			}
			if (!hope) {
				c.asked.widen();	// the nodes it adds are asked at once (AskedPeers::ask_due)
				break;
			}
		}
	// a dead end is looked for once everyone who can have the value has had the time to answer
	// (AskedPeers::answers_settled): a value of the step, the state cannot go on; the start's checkpoint, of a node
	// without a state, it cannot have the start (Get). Its record says so, and its client recomputes.
	if (c.asked.answers_settled(node.clock, wait))
		for (const ValueName &n : c.wait.values()) {
			if (c.wait.stuck() || !dead_end(c, n))
				continue;
			c.wait.stuck_at(now);
			log.transition("DeclareDeadEnd", c.id, c.attempt, "value=%s", trace_name(n).c_str());
			log.logf("request %u: a dead end at step %d (attempt %llu): value %d.%d%s of %d, the last stage at %d", c.id, n.step,
			     (unsigned long long)attempt_count(c.attempt), n.kind, n.allreduce,
			     n.slice ? (" slice " + std::to_string(n.slice - 1)).c_str() : "", n.at, c.peers.top(c.attempt));
			break;
		}
	// Pull: what is missing of the values partly in, and of those a node said it has, pulled: the pieces known lost at
	// once, the rest once the link is quiet (pull_pieces); the others asked about once nothing more comes of what it
	// waits for, each node again by its answers (ask)
	pull_pieces(c);
	ask(c);
}

// The values waited for of which pieces came, or that a node said it has, and the values coming in pieces that
// are not waited for yet (what the stage before hands on comes while this node computes the step before: a piece
// of it lost is pulled now, not once this node comes to wait for it, a round trip later): what is missing of each
// is pulled from one node, the first of ask_order; at once the pieces known lost (IncomingValue::lost), the others once the link
// has been quiet for Settings::quiet_ms (and, of a value whose first piece said when the rest would have left its
// sender, after that). Pieces came of it from that node since, the rest from it again; none came, from the next
// (a value pulled whole: from the same node once more first), and a node that gave none is asked again only once
// every node that can have it was. A checkpoint or a whole state coming in pieces is asked at this node's pace
// instead (BulkPulling::tick).
void Pulling::pull_pieces(NodeRequest &c)
{
	std::vector<ValueName> names = c.wait.values();
	for (const auto &[t, k] : c.values.all_coming())
		names.push_back(t);
	pull_pieces_of(c, std::move(names), false);
}

// A wait begins (Node::wait_for): of the values it waits for, those the evidence in hand already shows lost
// (known_lost: their senders passed them, or a piece of one is missing before one that came after it) are pulled now, as
// pull_pieces would pull them, not at the next tick: a node catching up waits for values their pushers passed long
// ago. Later evidence is acted on as it comes (a piece newly lost, made_by_in, answer_in) or at the tick (round: among
// it, a record by which a node that passed a value is the one that pushes it now); the other values wait for their own
// (a node said it has one: once every node asked has answered; the rest: once the link is quiet).
void Pulling::pull_lost(NodeRequest &c)
{
	pull_pieces_of(c, c.wait.values(), true);
}

// pull_pieces of values `names`: all of them, or only those known lost now (lost_only)
void Pulling::pull_pieces_of(NodeRequest &c, std::vector<ValueName> names, bool lost_only)
{
	std::set<ValueName> pulled;
	std::map<int, std::vector<PullItem>> by;	// one pull to each node
	for (const ValueName &n : names) {
		if (!ValueRoles::in_pieces(n))
			continue;
		const ValueName t = PullTiming::pulled_as(n, c.values, node.roles());
		if ((!lost_only || timing.known_lost(c, t)) && pulled.insert(t).second)
			pieces_pull(c, n, t, by);
	}
	send_pulls(c, by, true);
}

// What is missing of value n, pulled as t: whether it is pulled now, from which node and what of it (added to by)
void Pulling::pieces_pull(NodeRequest &c, const ValueName &n, const ValueName &t, std::map<int, std::vector<PullItem>> &by)
{
	const uint64_t now = node.now();
	const uint64_t q = ms_ns(node.set.quiet_ms);
	const PullStage stage = timing.stage_of(c, n);
	if (stage != PullStage::PIECES && stage != PullStage::ROUND)	// on its way, or nothing of it came and no node said it has it
		return;
	if (ValueRoles::bulk(n))	// at this node's pace (BulkPulling::tick)
		return;
	const IncomingValue *k = c.values.coming_of(t);
	const int shown = timing.sender_passed(c, t);	// lost by what came after it from the nodes that send it
	auto has = [&](int x) {
		if ((k && k->came_from(x)) || x == shown)
			return 2;
		if (const PullReply a = c.values.reply(n, x); a == HAS || a == COMING)
			return 2;
		return c.peers.has(x, n, c.attempt, node.directory, node.roles(), node.lay) ? 1 : 0;
	};
	// nothing of it came, a node has it, and the node it was asked for from has not answered yet (it gives it if
	// it fits a datagram): waited for. Not so for its pusher's "not yet": that shows the value is not lost, not
	// that it comes soon, and a pusher slower than the node that has it would set the stage's pace
	if (!k && c.asked.asked_for(node.roles().group(n), node.clock, node.set, c.values))
		return;
	// the rest of it said to be on its way from its sender (send_in_turn): only what is known lost; all that is
	// missing once its senders have passed it
	const bool quiet_rest = node.clock.reached(down.quiet_at()) && (!k || node.clock.reached(k->until + q));
	const bool rest = quiet_rest || shown >= 0;
	if (!rest && (!k || !k->lost()))
		return;
	if (!rest && timing.parity_coming(c, t, *k))
		return;
	const int missing = !k ? INT32_MAX : k->missing;
	const PiecePull *f = c.values.piece_pull(t);
	bool same = false;	// from the node pulled from once more
	// pulled lately: its pieces may not have begun to come. They begin when what that node sends before them has
	// gone, which this node cannot see: it waits quiet_ms, and as long as that node's last answer to a pull from
	// this node took (what it sent before then). Then by what came since (ValueWait::last_pull_over)
	if (f && f->node >= 0) {
		if (!node.clock.reached(f->t + q + c.asked.answer_time(f->node)))
			return;
		same = c.values.last_pull_over(t, missing, k && k->came_from(f->node));
	}
	std::vector<int> can = piece_givers(c, n, k, shown);
	std::erase_if(can, [&](int x) {
		return x == node.id || !node.lay.is_node(x) || (f && f->tried.count(x)) || (!has(x) && !node.roles().makes(node.directory[x].shard, n));
	});
	if (can.empty()) {	// every one asked: from the first again, and asked about as of everyone (ask)
		c.values.round_done(t);
		return;
	}
	const std::vector<int> order =
		node.ask_order(std::move(can), name_key(t), has, [&](int x) { return pushes_here(c, x, ValueRoles::output(n), node); });
	PullItem w;
	if (k)
		w = k->want(t, !rest);
	else {
		w.name = n;
		w.how = WANT_ALL;
		if (n.kind == V_HIDDEN)		// none of its push came: its input pulled whole (a node catching
						// up is not caught up by that step: catching_up)
			c.state.pulled_whole(n.step);
	}
	same = same && std::find(order.begin(), order.end(), f->node) != order.end();
	int from = same ? f->node : order[0];
	// partial sums (slices of them, of the sum) of one all-reduce pulled whole: from one node, in one pull (one
	// that has their sum gives it once for all of them)
	if (!same && w.how == WANT_ALL && ValueRoles::of_allreduce(n))
		for (int x : order)
			if (has(x) && by.count(x) && std::any_of(by[x].begin(), by[x].end(), [&](const PullItem &o) {
				    return o.how == WANT_ALL && o.name.kind == n.kind && o.name.allreduce == n.allreduce &&
					   o.name.step == n.step;
			    })) {
				from = x;
				break;
			}
	c.values.pulling_from(t, from, same && missing == INT32_MAX, missing, now);
	counts.pulled_pieces++;
	counts.lost_by_order += shown >= 0 && !quiet_rest;
	counts.pulled_partials += ValueRoles::of_allreduce(n);
	counts.pulled_inputs += n.kind == V_HIDDEN;
	by[from].push_back(w);
}

// The nodes that can give what is missing of value n: those its pieces came from (k), those that said they have it
// or it is on its way from them, the node that sends it and has passed it (shown), and those that can have it
// (targets), each once
std::vector<int> Pulling::piece_givers(const NodeRequest &c, const ValueName &n, const IncomingValue *k, int shown) const
{
	std::vector<int> can;
	if (k)
		for (const auto &[x, h] : k->from)
			can.push_back(x);
	if (const MissingValue *no = c.values.missing(n))
		for (const auto &[x, a] : no->answers)
			if (a == HAS || a == COMING)
				can.push_back(x);
	if (shown >= 0)
		can.push_back(shown);
	for (int x : targets(c, n, true))
		can.push_back(x);
	std::sort(can.begin(), can.end());
	can.erase(std::unique(can.begin(), can.end()), can.end());
	return can;
}

// A piece of value n, or of a checkpoint or a whole state (m.h.part; a whole one: true at once): put together with
// those that came (ValueStore::piece); true once it is whole, m then holding the whole. The pieces it now knows lost are
// pulled at once. A checkpoint's or a state's pieces are of one node's copy: of another's they are not taken (Node::
// checkpoint_msg, state_msg); they come at this node's pace, the rest asked a window at a time as they come (On its way,
// BulkPulling::ask_pieces).
bool Pulling::piece_in(NodeRequest &c, const ValueName &n, Msg &m, const ReturnPath &from, std::map<uint32_t, NodeRequest> &requests)
{
	const uint64_t now = node.now();
	if (!m.h.part) {
		c.values.drop_coming(n);
		return true;
	}
	const ValueStore::PieceCame p = c.values.piece(n, m, from, now, link);
	switch (p.outcome) {
	case ValueStore::PieceCame::OTHER_COPY:
	case ValueStore::PieceCame::WRONG:
		counts.pieces_wrong++;
		return false;
	case ValueStore::PieceCame::AGAIN:
		counts.pieces_again++;
		if (p.newly_lost)
			pull_pieces(c);
		return false;
	case ValueStore::PieceCame::NEW:
		counts.pieces_taken++;
		if (ValueRoles::bulk(n))
			bulk.piece_came(m.h.src, p.trip, requests);
		else if (p.newly_lost)
			pull_pieces(c);
		return false;
	case ValueStore::PieceCame::WHOLE:
		break;
	}
	counts.pieces_taken++;
	counts.pieces_whole++;
	if (ValueRoles::bulk(n))	// its window is free for the others
		bulk.ask_pieces(requests);
	return true;
}

}	// namespace protocol
