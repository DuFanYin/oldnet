// Serving pulls (pull_serving.h).
#include "protocol/node/delivery/pull_serving.h"

#include <algorithm>

#include "protocol/node/delivery/value_msgs.h"
#include "protocol/reduce.h"


namespace protocol {

// Pull, pulled: the value if this node has it, whoever pulls; else its record, with the names. Pulled partial sums of
// an all-reduce whose sum it has, it gives the sum, once; a slice of a sum it holds whole, it cuts from it and gives. A value asked about (PullMode::ask) that is larger than a
// datagram, or asked only to say about (PullMode::say), is not given: the record says the node has it (name_have), and the
// node that asked pulls its pieces from one node. A value in flight to the node that pulls (it has not left this
// node's link yet) is not sent again: the record says so (name_in_flight). So of a checkpoint it has:
// it goes later (read off the loop, then behind what else this node sends: In flight). A value it makes and has not
// made yet, while in flight to it: the node that asked is told when it is made (promise).
void PullServing::pull_msg(const Msg &m, const ReturnPath &from)
{
	PullMsg p;
	if (!decode(m, p))
		return;
	PullAnswer a{ from, m.h.src, (int32_t)p.waited_ms, {}, {}, transport.up.free_at(node.now()) };
	for (const PullItem &w : p.items)
		answer_item(w, a);
	say_not(a);
}

// One thing pulled, w: given if this node has it, else said no to (with why, if it can say), or promised
void PullServing::answer_item(const PullItem &w, PullAnswer &a)
{
	const ValueName &n = w.name;
	if (n.kind == v_token) {
		if (const HeldToken *y = c.values().token(n.step)) {
			if (y->mine)
				pushes.pulled(c.id(), a.src, n, a.waited);
			answer(a, token_msg(c, n.step, *y, node, transport));
			return;
		}
	} else if (n.kind == v_request) {
		if (c.shape().has_request()) {	// in pieces, the way the pull came, as a value's
			Msg r = request_msg();
			size_t pieces = 0;
			transport.answer_run(a.from, PieceRun::of(r.h, bytes_of(std::move(r.data)), (size_t)link.piece_max()), &pieces);
			return;
		}
	} else if (ValueRoles::bulk(n)) {
		if (answer_bulk(w, a))
			return;
	} else if (answer_held(w, a))
		return;
	a.nots.push_back(n);
	if (c.computing().beyond(n, c.kv_cache(), node.roles(), node.shard))
		a.nots.back().kind |= name_beyond;
	else if (w.how != PullMode::these)	// in flight to it: tells the node when it has made it
		promise(n, a.src, w.how == PullMode::ask);
}

// A checkpoint or a KV cache pulled, w: true if answered. A checkpoint it has goes later (read, then behind what else
// it sends): in flight, as a value not yet off its link up. So the node pulling it, which may not have heard of this
// node (it does not store the node's shard: it is not a neighbour), does not take it as failed nor that checkpoint for a
// lost value. Pieces asked by piece (a window, or those missing): they come, nothing said; but those asked again that wait
// here still (this node's link up is busy with what goes before them): said to be in flight, and for how long, so
// that the taker neither takes them for missing again nor this node as failed. So of a KV cache it gave: what is missing
// of it, from its bytes while it has them (give_kv_cache)
bool PullServing::answer_bulk(const PullItem &w, PullAnswer &a)
{
	const ValueName &n = w.name;
	bool waiting = false;
	const MsgHeader h = transport.msg(MsgKind::checkpoint, c.tag(node.now())).h;	// a checkpoint's
	uint64_t queued_until = 0;	// waiting its turn (GiveQueue): in flight from then on, about
	if (!(n.kind == v_checkpoint ? giving.give_checkpoint(h, w, a.from, &waiting, &queued_until) : give_kv_cache(w, a.from, &waiting)))
		return false;
	if (w.how == PullMode::these && !waiting)
		return true;
	a.nots.push_back(n);
	a.nots.back().kind |= name_in_flight;
	a.until = std::max(a.until, queued_until ? queued_until : giving.given_until({ c.id(), n, a.src }));
	return true;
}

// Any other value pulled, w, that this node keeps: true if answered. A partial sum whose all-reduce's sum this node has:
// wanted by piece, its pieces (the node that pulls has the rest of it), when this node has it still (its own: summed);
// wanted whole or asked about, the sum, once for all of the all-reduce's partial sums wanted. The sum of a partial sum's
// slice is the sum's same slice: held, or cut from the sum held whole
bool PullServing::answer_held(const PullItem &w, PullAnswer &a)
{
	const ValueName &n = w.name;
	const ValueRoles r = node.roles();
	const std::optional<ValueName> sum = r.sum_for(n);
	const std::optional<Value> sum_cut = sum && !c.values().has(*sum) ? cut_slice(*sum) : std::nullopt;
	const bool by_sum = sum && (w.how != PullMode::these || !c.values().has(n)) && (c.values().has(*sum) || sum_cut);
	if (c.values().has(n) && !by_sum) {	// a slice of the sum: made here, this node's rank's
		give_value(w, n, c.values().at(n), n.kind != v_sum || r.whole_or_rank_here(n), a);
		return true;
	}
	if (const std::optional<Value> cut = cut_slice(n)) {
		give_value(w, n, *cut, false, a);
		return true;
	}
	if (!by_sum)
		return false;
	const ValueName &s = *sum;
	if (a.sums.insert(s).second)
		give_value(w, s, sum_cut ? *sum_cut : c.values().at(s), !sum_cut && n.at == node.shard, a);
	else if (!sum_cut && n.at == node.shard && c.values().at(s).mine && w.how == PullMode::all)
		pushes.pulled(c.id(), a.src, s, a.waited);
	return true;
}

// The value vn this node has, as w wants it. Of one it made (made_here), pulled by a node that had none of it: evidence
// that its pushes miss that node, if it waited for it since before the value should have come (Pushes::pulled). The head's input
// a node of another stage comes to only when its partial sum of the head is pulled from it: its pull is the evidence
// The slices of a sum are its parts (protocol/reduce.h, join_slices): slice s is the own bytes of the shard of rank s, then
// slice s of what is added. A node holding the sum whole has every slice so: one asked for, as it is (bit for bit the
// slice its rank's node adds), not kept here (a node keeps the form it took)
std::optional<Value> PullServing::cut_slice(const ValueName &n) const
{
	if (n.kind != v_sum || !n.slice || c.values().has(n))
		return std::nullopt;
	ValueName whole = n;
	whole.slice = 0;
	const Value *v = c.values().of(whole);
	const std::optional<AllreduceBytes> b = forms.bytes_of(n.at, n.allreduce);
	const size_t P = (size_t)node.layout.P, own = b ? b->own * (size_t)(v ? v->T : 0) : 0;
	if (!v || !b || v->data->size() < P * own)
		return std::nullopt;
	const int s = ValueRoles::slice_rank(n);
	const ByteRange sl = slice_of(v->data->size() - P * own, s, node.layout.P);
	Value cut = *v;
	std::vector<char> d(v->data->begin() + (long)(s * own), v->data->begin() + (long)((s + 1) * own));
	d.insert(d.end(), v->data->begin() + (long)(P * own + sl.at), v->data->begin() + (long)(P * own + sl.at + sl.size));
	cut.data = bytes_of(std::move(d));
	return cut;
}

void PullServing::give_value(const PullItem &w, const ValueName &vn, const Value &v, bool made_here, PullAnswer &a)
{
	const int src = a.src;
	ValueName said = w.name;
	const bool fits = v.data->size() <= (size_t)link.piece_max();
	if (made_here && v.mine && (w.how == PullMode::all || (w.how == PullMode::ask && fits)))
		pushes.pulled(c.id(), src, vn, a.waited);
	if (sent.of(vn, v).in_flight(src, node.now()))
		said.kind |= name_in_flight;
	else if ((w.how == PullMode::ask && !fits) || w.how == PullMode::say)
		said.kind |= name_have;
	else {
		counts.answered++;
		if (!node.layout.is_node(src)) {		// a coordinator's or a requester's: a token, one datagram
			Msg m = value_msg(c, vn, v, node, transport);
			counts.answered_bytes += m.data.size();
			transport.answer(a.from, std::move(m));
		} else {
			// in pieces, the way the pull came (Transport::answer_run)
			const PullItem *these = w.how == PullMode::these && vn == w.name ? &w : nullptr;
			PieceRun run = PieceRun::of(value_msg_header(c, vn, v, node, transport), v.data, (size_t)link.piece_max());
			run.w = these;
			size_t pieces = 0;
			const size_t bytes = transport.answer_run(a.from, run, &pieces);
			counts.answered_bytes += bytes;
			if (these) {
				counts.repaired += pieces;
				counts.repaired_bytes += bytes;
			} else if (ValueRoles::of_allreduce(vn))
				counts.partials_whole_bytes += bytes;
		}
		sent.record_sent(vn, v, src, transport.up.free_at(node.now()));
		return;
	}
	a.nots.push_back(said);
}

// A token or the request, given whole
void PullServing::answer(const PullAnswer &a, Msg &&m)
{
	counts.answered++;
	counts.answered_bytes += m.data.size();
	transport.answer(a.from, std::move(m));
}

// What was pulled and not given, said no to in one record, with the names and why (to a node: a coordinator asks again)
void PullServing::say_not(const PullAnswer &a)
{
	if (a.nots.empty() || !node.layout.is_node(a.src))
		return;
	const uint64_t now = node.now();
	counts.said_no += !a.nots.empty();
	const RecordMsg r{ .why = rec_no,
			   .in_flight_ms = (int64_t)((a.until > now ? a.until - now : 0) / 1000000),	// name_in_flight: how long
			   .record = own.next_record(false),
			   .names = a.nots };
	for (Msg &m : record_msgs(transport.msg(MsgKind::record, c.tag(now)), r, (size_t)link.datagram_max))
		transport.answer(a.from, std::move(m));
}

// the request as this node has it, with the generated tokens it has from the first on
Msg PullServing::request_msg() const
{
	const uint64_t now = node.now();
	Request r = c.shape().request();
	r.tokens = c.values().tokens_in_order(c.shape().M());
	Msg m = transport.msg(MsgKind::request, c.tag(now));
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
void PullServing::promise(const ValueName &n, int src, bool ask)
{
	// what it promises, it makes: of no KV cache, its partial sums of the head on a stage before the last
	const ValueRoles r = node.roles();
	if (!node.layout.is_node(src) || !r.makes(node.shard, n))
		return;
	if (!r.goes_with_kv_cache(n) ? !node.ready
			   : !can_progress_from(c, node.ready) || c.kv_cache().done() != n.step - 1 ||
				     c.computing().beyond(n, c.kv_cache(), r, node.shard))
		return;
	promised.promise(n, src, ask, c.kv_cache().done(), r);
	head_demands.asked(n);	// a partial sum of the head: its rows are to be computed (head_input_missing)
}

// A value this node made, pushed (kept as v): the nodes promised told (tell_promised), but those its push went to
void PullServing::fulfil_promises(const ValueName &n)
{
	const Value &v = c.values().at(n);
	tell_promised(n, [&] { return value_msg(c, n, v, node, transport); }, v.data->size() <= (size_t)link.piece_max(),
		      [&](int x) { return sent.of(n, v).pushed_to(x); });
}

// The token of step `step`, pushed to `pushed`: the nodes promised it told
void PullServing::fulfil_token_promises(int32_t step, const std::vector<int> &pushed)
{
	const HeldToken *y = c.values().token(step);
	if (!y)
		return;
	const Msg m = token_msg(c, step, *y, node, transport);
	tell_promised(ValueName{ v_token, 0, 0, step }, [&] { return m; }, true,
		      [&](int x) { return std::find(pushed.begin(), pushed.end(), x) != pushed.end(); });
}

// The value n is made (msg_of: its message, fits: in a datagram): the nodes promised are told, unless this node's
// push went to them: given it when they asked for it (PullMode::ask) and it fits a datagram, else told that this node has
// it (name_have; they pull its pieces from one node). Only a node that waited and asked is told: no message more when
// nothing fails.
void PullServing::tell_promised(const ValueName &n, const std::function<Msg()> &msg_of, bool fits,
				const std::function<bool(int)> &pushed)
{
	const uint64_t now = node.now();
	const std::map<int, bool> askers = promised.take(n);
	head_demands.made(n);
	for (const auto &[x, ask] : askers) {
		if (pushed(x))
			continue;
		counts.promises_fulfilled++;
		if (ask && fits) {
			if (n.kind == v_token)
				transport.answer(ReturnPath{ x }, msg_of());
			else {	// in pieces, one datagram when it fits (the message lives while they go)
				Msg v = msg_of();
				transport.send_run(x, PieceRun::of(v.h, bytes_of(std::move(v.data)), (size_t)link.piece_max()));
			}
			continue;
		}
		Msg a = transport.msg(MsgKind::record, c.tag(now));
		ValueName said = n;
		said.kind |= name_have;
		RecordMsg no;
		no.why = rec_no;
		no.in_flight_ms = 0;	// none in flight (name_in_flight)
		no.record = own.next_record(false);
		no.names = { said };
		encode(a, no);
		transport.answer(ReturnPath{ x }, std::move(a));
	}
}

// A KV cache it gives to node x is in flight: x is told so, and until when it will have left this node's link up (aux: 1
// + the milliseconds, as a "no"'s name_in_flight), the way x's ask came
void PullServing::say_kv_cache_in_flight(const ReturnPath &asker, const ValueName &n)
{
	const uint64_t now = node.now();
	const uint64_t until = giving.given_until({ c.id(), n, asker.src });
	Msg a = transport.msg(MsgKind::kv_cache, c.tag(now));
	encode(a.h, BulkHeader{ n, (int64_t)((until > now ? until - now : 0) / 1000000) });
	transport.answer(asker, std::move(a));
}

// The rest of a KV cache it gave to node src (the pieces w wants: a window src asks, or those it misses), from its
// bytes while it has them, behind what else it sends, the way the pull came; asked whole, nothing while it is in
// flight to src; pieces asked that wait here still for src, not again (waiting). False: they are gone.
bool PullServing::give_kv_cache(const PullItem &w, const ReturnPath &from, bool *waiting)
{
	const uint64_t now = node.now();
	const int src = from.src;
	const ValueName &n = w.name;
	auto g = transport.up.bytes(c.id(), n);
	if (!g)
		return false;
	if (w.how != PullMode::these && giving.given_in_flight({ c.id(), n, src }))
		return true;
	Msg a = transport.msg(MsgKind::kv_cache, c.tag(now));
	encode(a.h, BulkHeader{ n });
	counts.kv_caches_given_bytes += transport.send_given({ c.id(), n, src }, from.via, a.h, *g, w.how == PullMode::these ? &w : nullptr, waiting);
	return true;
}

// A KV cache asked for, Z(q, i), the KV cache alone, packed once (data): in pieces behind everything else this node
// sends, to each node that asked, the way its ask came; each told at once that it is in flight, and until when. Packed
// again of the same step, it is the same bytes: its pieces make one with an earlier copy's of this node
void PullServing::give_snapshot(std::vector<char> &&packed)
{
	const uint64_t now = node.now();
	const ValueName n{ v_kv_cache, 0, node.shard, c.kv_cache().done() };
	auto data = std::make_shared<const std::vector<char>>(std::move(packed));
	transport.up.hold_given(c.id(), n, data);
	Msg m = transport.msg(MsgKind::kv_cache, c.tag(now));
	encode(m.h, BulkHeader{ n });
	for (const auto &[x, through] : transfer.asked_by()) {
		counts.kv_caches_given++;
		counts.kv_caches_given_bytes += transport.send_given({ c.id(), n, x }, through, m.h, *data, nullptr);
		transfer.gave(x, n);
	}
	for (const auto &[x, through] : transfer.asked_by())
		say_kv_cache_in_flight(ReturnPath{ x, through }, n);
}

// A node of this node's shard asks for its KV cache (it is catching up: catching_up). Given if this node can progress
// and is farther on: a KV cache given to it and still of use is in flight, not given again (it is told so); else the
// snapshot is taken, and given to each node that asked once it is in (give_snapshot)
bool PullServing::kv_cache_ask_msg(const Msg &m, const ReturnPath &from)
{
	const uint64_t now = node.now();
	if (!node.set.kv_cache_transfer || !node.layout.is_node(m.h.src) || m.h.from != node.shard)	// not of this shard
		return false;
	transfer.kv_cache_asked_by(m.h.src, now);	// it is catching up (catching_up)
	const int32_t asker_done = kv_cache_ask(m).done;
	if (!can_progress_from(c, node.ready) || c.kv_cache().done() <= asker_done)	// or it is as far as this node
		return false;
	// A KV cache given to it and still of use is in flight: not given again, it is told so
	if (const ValueName *g = transfer.given_to(m.h.src);
	    g && g->step > asker_done && giving.given_in_flight({ c.id(), *g, m.h.src })) {
		say_kv_cache_in_flight(from, *g);
		return false;
	}
	transfer.asked(m.h.src, from.via);
	return !c.kv_cache().snapshot_pending() && !c.computing().on();
}

// ---- a checkpoint given (In flight)

bool BulkGiving::given_in_flight(const BulkId &g) const
{
	const auto &[r, n, x] = g;
	auto rd = n.kind == v_checkpoint ? checkpoints.reading().find({ r, n.at, n.step }) : checkpoints.reading().end();
	if (rd != checkpoints.reading().end())
		for (const auto &[k, w] : rd->second.to)
			if (k.src == x)
				return true;
	return transport.up.in_flight(node.now(), g);
}

uint64_t BulkGiving::given_until(const BulkId &g) const
{
	const auto &[r, n, x] = g;
	return transport.up.until(node.now(), g, n.kind == v_checkpoint && checkpoints.reading().count({ r, n.at, n.step }));
}

// A checkpoint pulled: one already given (its bytes on the link up) or being read is joined at once; any other waits its
// turn, after those before it (give_waiting)
bool BulkGiving::give_checkpoint(const MsgHeader &h, const PullItem &w, const ReturnPath &from, bool *waiting, uint64_t *queued_until)
{
	const int src = from.src;
	const ValueName &n = w.name;
	if (!checkpoints.has(h.request_id, n.at, n.step))
		return false;
	if (w.how != PullMode::these && given_in_flight({ h.request_id, n, src }))
		return true;
	PullItem all = w;
	if (all.how != PullMode::these)
		all.how = PullMode::all;
	if (transport.up.bytes(h.request_id, n) || checkpoints.reading().count({ h.request_id, n.at, n.step })) {
		checkpoints_waiting.remove(src, n);
		serve_checkpoint(h, all, from, waiting);
		return true;
	}
	checkpoints_waiting.put(from, n, CheckpointAsk{ h, all });
	give_waiting();
	if (auto ahead = checkpoints_waiting.place(src, n)) {	// its turn waited for: in flight from then on, about
		if (waiting)
			*waiting = true;
		if (queued_until)
			*queued_until = turn_at(*ahead, last_checkpoint_bytes);
	}
	return true;
}

// A checkpoint given now: its bytes still on the link up, or read (gone meanwhile: nothing; the asker, told it was in
// flight, asks again when that time is past, and hears it is not here)
void BulkGiving::serve_checkpoint(const MsgHeader &h, const PullItem &w, const ReturnPath &from, bool *waiting)
{
	const ValueName &n = w.name;
	if (!checkpoints.has(h.request_id, n.at, n.step))
		return;
	if (auto g = transport.up.bytes(h.request_id, n))
		answer_checkpoint(h, n.at, n.step, from, *g, w, waiting);
	else
		checkpoints.read_for(h.request_id, n.at, n.step, from, PullItem(w));
}

// The checkpoints whose bytes this node holds to give, read or being read, for a pull or for its copies, or given lately:
// at most checkpoints_given_most at once, as its copies are (CheckpointReplication::copy_begins), so what it holds of them
// is bounded (protocol/memory.h); one more waits its turn (GiveQueue)
bool BulkGiving::checkpoint_room(uint32_t request_id, const ValueName &n) const
{
	std::set<std::tuple<uint32_t, int32_t, int32_t>> held = transport.up.checkpoints_given(node.now(), ms_ns(node.set.ask_after_ms));
	for (const auto &[k, r] : checkpoints.reading())
		held.insert(k);
	return held.count({ request_id, n.at, n.step }) || (int)held.size() < checkpoints_given_most;
}

// A range of a shard is given while fewer than shard_ranges_in_turn are being read or have pieces on the link up
bool BulkGiving::range_room(int q, int r) const
{
	return shards.being_read(q, r) || shards.reading() + transport.up.holds(v_shard) < shard_ranges_in_turn;
}

// When an ask with `ahead` before it in its queue is given, about: once what the link up holds has left, and each before
// it, of `bytes` (what such a one was), has
uint64_t BulkGiving::turn_at(size_t ahead, uint64_t bytes) const
{
	const uint64_t now = node.now();
	return transport.up.until(now, BulkId{}, true) + (uint64_t)(ahead + 1) * link.up_ns(bytes);
}

void BulkGiving::give_waiting()
{
	while (!ranges_waiting.empty() && range_room(ranges_waiting.front().name.at, ranges_waiting.front().name.step)) {
		auto w = ranges_waiting.take();
		serve_range(w->name, w->ask, w->from);
	}
	while (!checkpoints_waiting.empty()) {
		const auto &f = checkpoints_waiting.front();
		if (checkpoints.has(f.ask.h.request_id, f.name.at, f.name.step) && !checkpoint_room(f.ask.h.request_id, f.name))
			break;
		auto w = checkpoints_waiting.take();
		serve_checkpoint(w->ask.h, w->ask.w, w->from);
	}
}

void BulkGiving::answer_checkpoint(const MsgHeader &h, int32_t q, int32_t step, const ReturnPath &asker, const std::vector<char> &data,
				    const PullItem &w, bool *waiting)
{
	MsgHeader a = h;
	encode(a, BulkHeader{ ValueName{ v_checkpoint, 0, q, step } });
	const size_t bytes = transport.send_given({ h.request_id, ValueName{ v_checkpoint, 0, q, step }, asker.src }, asker.via, a, data,
						  w.how == PullMode::these ? &w : nullptr, waiting);
	last_checkpoint_bytes = data.size();
	counts.checkpoints_answered++;
	counts.checkpoints_answered_bytes += bytes;
}

void BulkGiving::checkpoint_read(const NodeRequest &c, const ValueName &n, const std::vector<char> &data,
				 const std::map<ReturnPath, std::vector<PullItem>> &to)
{
	const MsgHeader h = transport.msg(MsgKind::checkpoint, c.tag(node.now())).h;
	for (const auto &[asker, items] : to)
		for (const PullItem &w : items)
			answer_checkpoint(h, n.at, n.step, asker, data, w);
}

// A range of a shard pulled: one already given (its bytes on the link up) or being read is joined at once; any other
// waits its turn, after those before it (give_waiting), the taker told about how long
void BulkGiving::give_shard_range(const PullItem &w, const ReturnPath &from)
{
	const int q = w.name.at, r = w.name.step;
	const ValueName n{ v_shard, 0, q, r };
	if (!shards.has(q) || r < 0 || r >= shards.ranges(q)) {
		shard_range_none(n, from, not_stored);
		return;
	}
	if (shards.being_read(q, r) || transport.up.bytes(0, n)) {
		ranges_waiting.remove(from.src, n);
		serve_range(n, w, from);
		return;
	}
	ranges_waiting.put(from, n, w);
	give_waiting();
	if (auto ahead = ranges_waiting.place(from.src, n)) {
		const uint64_t at = turn_at(*ahead, link.shard_range_bytes()), now = node.now();
		shard_range_none(n, from, queued, (uint32_t)((at > now ? at - now : 0) / 1000000));
	}
}

// A range of a shard given now: its bytes still on the link up, or read
void BulkGiving::serve_range(const ValueName &n, const PullItem &w, const ReturnPath &from)
{
	if (!shards.has(n.at)) {
		shard_range_none(n, from, not_stored);
		return;
	}
	if (auto g = transport.up.bytes(0, n))
		answer_shard_range(n, from, *g, w);
	else
		shards.read_for(n.at, n.step, from, PullItem(w));
}

void BulkGiving::shard_range_read(const ValueName &n, const std::vector<char> &data,
				  const std::map<ReturnPath, std::vector<PullItem>> &to) const
{
	counts.shard_ranges_read++;
	for (const auto &[asker, items] : to)
		for (const PullItem &w : items)
			answer_shard_range(n, asker, data, w);
}

void BulkGiving::shard_range_none(const ValueName &n, const ReturnPath &asker, int32_t why, uint32_t wait_ms) const
{
	Msg m = transport.msg(MsgKind::shard);
	encode(m, NotGiven{ n, why, wait_ms });
	transport.answer(asker, std::move(m));
}

void BulkGiving::answer_shard_range(const ValueName &n, const ReturnPath &asker, const std::vector<char> &data, const PullItem &w) const
{
	MsgHeader a = transport.msg(MsgKind::shard).h;
	encode(a, BulkHeader{ n });
	const size_t bytes = transport.send_given({ 0, n, asker.src }, asker.via, a, data, w.how == PullMode::these ? &w : nullptr);
	counts.shard_bytes_given += bytes;
}

}	// namespace protocol
