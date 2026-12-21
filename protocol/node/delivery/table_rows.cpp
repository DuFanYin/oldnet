// The tables' rows of a step, pulled and given (table_rows.h).
#include "protocol/node/delivery/table_rows.h"

#include <algorithm>

namespace protocol {

std::optional<std::vector<char>> TableRowsPulling::take(const NodeRequest &c, int32_t i, int T, std::vector<int32_t> &&tokens)
{
	const ValueName n{ v_rows, 0, node.layout.stage(node.shard), i };
	auto it = coming.find(c.id());
	if (it != coming.end() && (!(it->second.name == n) || it->second.tokens != tokens)) {
		coming.erase(it);
		it = coming.end();
	}
	if (it == coming.end()) {
		Coming &k = coming[c.id()];
		k.tag = c.tag(node.now());
		k.name = n;
		k.T = T;
		k.tokens = std::move(tokens);
		ask(k, true);
		return std::nullopt;
	}
	if (!it->second.whole)
		return std::nullopt;
	std::vector<char> rows = std::move(*it->second.whole);
	coming.erase(it);
	counts.rows_pulled++;
	return rows;
}

// Of the next node: of those that hold the tables (by the layout) among the holders of this node's shard (they store a
// shard of its stage), alive, in the ask order, the first not passed; once every one is, from the first again
void TableRowsPulling::ask(Coming &k, bool next)
{
	const uint64_t now = node.now();
	if (next || k.node < 0) {
		if (k.node >= 0)
			k.passed.insert(k.node);
		std::vector<int> can;
		for (int x : node.directory.shard_holders(node.shard))
			if (x != node.id && node.layout.holds_tables(x, k.name.at) && node.contacts.alive(x))
				can.push_back(x);
		can = node.ask_order(std::move(can), name_key(k.name), [](int) { return 0; }, [](int) { return false; });
		auto it = std::find_if(can.begin(), can.end(), [&](int x) { return !k.passed.count(x); });
		if (it == can.end() && !can.empty()) {
			k.passed.clear();
			it = can.begin();
		}
		k.node = it != can.end() ? *it : -1;
		if (k.node < 0)
			return;
	}
	RowsAsk a;
	a.what.name = k.name;
	a.what.how = PullMode::all;
	if (k.in.count > 0)	// the pieces not here
		a.what = k.in.want(k.name, false, these_span_most((size_t)link.datagram_max));
	a.T = k.T;
	a.tokens = k.tokens;
	Msg m = transport.msg(MsgKind::rows_ask, k.tag);
	encode(m, a);
	transport.ask_to(k.node, std::move(m));
	k.asked = now;
	k.told = 0;
}

std::optional<uint32_t> TableRowsPulling::piece_in(Msg &m)
{
	auto it = coming.find(m.h.request_id);
	if (it == coming.end() || !(bulk_header(m.h).name == it->second.name) || it->second.whole)
		return std::nullopt;
	Coming &k = it->second;
	if (NotGiven none; decode(m, none)) {
		if (m.h.src == k.node && none.why == queued)	// given in its turn: waited for, not asked of another
			k.told = node.now() + ms_ns(none.wait_ms);
		else if (m.h.src == k.node)
			ask(k, true);
		return std::nullopt;
	}
	if (!m.h.part)
		k.whole = std::move(m.data);
	else if (k.in.add(node.now(), m.h.src, m, (size_t)link.piece_max()) == IncomingValue::PieceOutcome::whole)
		k.whole = k.in.whole();
	if (!k.whole)
		return std::nullopt;
	return m.h.request_id;
}

void TableRowsPulling::tick()
{
	const uint64_t now = node.now();
	bool waiting = false, any = false;	// rows coming; a node alive that holds the tables
	for (auto &[r, k] : coming) {
		if (k.whole)
			continue;
		waiting = true;
		for (int x : node.directory.shard_holders(node.shard))
			any = any || (x != node.id && node.layout.holds_tables(x, k.name.at) && node.contacts.alive(x));
		if (k.node < 0 || !node.contacts.alive(k.node)) {
			ask(k, true);
			continue;
		}
		const bool came = k.in.count > 0 && k.in.last > k.asked;	// something since the ask
		const uint64_t due = came ? k.in.last + ms_ns(node.set.missing_timeout_ms) + down.answer_time(k.node)
					  : std::max(k.asked, k.told) + ms_ns(node.set.ask_after_ms);
		if (node.clock.reached(due))
			ask(k, !came);
	}
	no_holder_since = !waiting || any ? 0 : no_holder_since ? no_holder_since : now;
}

bool TableRowsPulling::failed() const
{
	return no_holder_since && node.clock.reached(no_holder_since + ms_ns(node.set.failure_timeout_ms));
}

void TableRowsPulling::forget(uint32_t request_id)
{
	coming.erase(request_id);
}

void TableRowsPulling::stop()
{
	coming.clear();
	no_holder_since = 0;
}

void TableRowsGiving::ask_in(const Msg &m, const ReturnPath &from)
{
	RowsAsk a;
	if (!decode(m, a))
		return;
	const ValueName &n = a.what.name;
	if (!node.layout.holds_tables(node.id, n.at))
		none(m.h.request_id, n, from, not_stored);
	else if ((int)reading.size() >= rows_reads_most) {	// its turn waited for (GiveQueue): about as many reads as before it
		const size_t ahead = waiting.put(from, n, WaitingAsk{ m.h.request_id, std::move(a) });
		none(m.h.request_id, n, from, queued, (uint32_t)((ahead / rows_reads_most + 1) * read_ns / 1000000));
	} else
		read(m.h.request_id, std::move(a), from);
}

void TableRowsGiving::read(uint32_t request_id, RowsAsk &&a, const ReturnPath &from)
{
	const ValueName n = a.what.name;
	reading.push_back(Reading{ request_id, a.what, from, node.now() });
	storage.rows_read(request_id, n.at, n.step, a.T, std::move(a.tokens));
}

void TableRowsGiving::read_done(uint32_t request_id, int g, int32_t step, bool ok, std::vector<char> &&data)
{
	auto it = std::find_if(reading.begin(), reading.end(), [&](const Reading &r) {
		return r.request_id == request_id && r.what.name.at == g && r.what.name.step == step;
	});
	if (it == reading.end())
		return;
	const Reading r = std::move(*it);
	reading.erase(it);
	read_ns = node.now() - r.since;
	if (auto w = waiting.take())	// the next in its turn
		read(w->ask.request_id, std::move(w->ask.a), w->from);
	if (!ok) {
		none(request_id, r.what.name, r.to, not_stored);
		return;
	}
	MsgHeader h = transport.msg(MsgKind::rows, RequestTag{ request_id }).h;
	encode(h, BulkHeader{ r.what.name });
	PieceRun run = PieceRun::of(h, bytes_of(std::move(data)), (size_t)link.piece_max());
	run.w = r.what.how == PullMode::these ? &r.what : nullptr;
	size_t pieces = 0;
	counts.rows_read++;
	counts.rows_bytes_given += transport.answer_run(r.to, run, &pieces);
}

void TableRowsGiving::none(uint32_t request_id, const ValueName &n, const ReturnPath &to, int32_t why, uint32_t wait_ms) const
{
	Msg m = transport.msg(MsgKind::rows, RequestTag{ request_id });
	encode(m, NotGiven{ n, why, wait_ms });
	transport.answer(to, std::move(m));
}

}	// namespace protocol
