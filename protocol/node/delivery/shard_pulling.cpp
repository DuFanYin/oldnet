// Pulling a shard's weights into this node's storage (shard_pulling.h).
#include "protocol/node/delivery/shard_pulling.h"

#include <algorithm>

namespace protocol {

void ShardPulling::begin(int shard)
{
	stop();
	q = shard;
	began = node.now();
	stored.pull_begins(q);
	ranges_.assign((size_t)stored.ranges(q), Range{});
	begin_ranges();
}

void ShardPulling::stop()
{
	if (q >= 0 && stored.pulling() == q)
		stored.pull_ends();
	q = -1;
	no_holder_since = 0;
	ranges_.clear();
	holders.clear();
	gave.clear();
	rcv = Receiving{};
}

void ShardPulling::ask(int x, int r)
{
	rcv.expect(name(r), (int)pieces_in(stored.span(q, r).second, (size_t)link.piece_max()), x, node.now());
	ranges_[(size_t)r] = Range{ x };
	holders[x].ranges++;
}

void ShardPulling::drop(int r)
{
	Range &g = ranges_[(size_t)r];
	if (g.holder < 0)
		return;
	holders[g.holder].ranges--;
	rcv.drop_incoming(name(r));
	rcv.pieces_dropped(name(r));
	g = Range{};
	counts.shard_ranges_dropped++;
}

void ShardPulling::take(int r, std::vector<char> &&data)
{
	Range &g = ranges_[(size_t)r];
	holders[g.holder].ranges--;
	gave.insert(g.holder);
	g = Range{};
	rcv.drop_incoming(name(r));	// a range of one datagram came whole, not in pieces
	counts.shard_ranges_pulled++;
	stored.write(r, std::move(data));
	begin_ranges();
}

bool ShardPulling::asked_all(int x) const
{
	for (int r = 0; r < (int)ranges_.size(); r++)
		if (ranges_[(size_t)r].holder == x) {
			const IncomingValue *k = rcv.incoming_of(name(r));
			if (!k || !k->asked.rounds || k->to_ask() > 0)
				return false;
		}
	return true;
}

BulkPiece ShardPulling::piece_in(Msg &m, const ReturnPath &from)
{
	const ValueName n = bulk_header(m.h).name;
	const int x = m.h.src, r = n.step;
	if (q < 0 || n.kind != v_shard || n.at != q || r < 0 || r >= (int)ranges_.size() || ranges_[(size_t)r].holder != x)
		return {};
	const uint64_t now = node.now();
	if (NotGiven none; decode(m, none)) {
		if (none.why == queued) {	// given in its turn: waited for till then, not asked again nor of another
			rcv.source_told(n, x, now + ms_ns(none.wait_ms));
			return {};
		}
		holders[x].none = true;		// it does not store the shard
		for (int i = 0; i < (int)ranges_.size(); i++)
			if (ranges_[(size_t)i].holder == x)
				drop(i);
		return {};
	}
	if (!m.h.part) {	// a range of one datagram
		take(r, std::move(m.data));
		return BulkPiece{ BulkPiece::What::whole, x, 0 };
	}
	const Receiving::PieceCame p = rcv.piece(n, m, from, now, link);
	switch (p.outcome) {
	case Receiving::PieceCame::Outcome::other_copy:
	case Receiving::PieceCame::Outcome::wrong:
		counts.pieces_wrong++;
		return {};
	case Receiving::PieceCame::Outcome::again:
		counts.pieces_again++;
		return {};
	case Receiving::PieceCame::Outcome::added:
		counts.pieces_taken++;
		return BulkPiece{ BulkPiece::What::came, x, p.trip };
	case Receiving::PieceCame::Outcome::whole:
		break;
	}
	counts.pieces_taken++;
	counts.pieces_whole++;
	take(r, std::move(m.data));
	return BulkPiece{ BulkPiece::What::whole, x, 0 };
}

void ShardPulling::tick()
{
	if (q < 0)
		return;
	for (int r = 0; r < (int)ranges_.size(); r++) {
		const Range &g = ranges_[(size_t)r];
		if (g.holder < 0)
			continue;
		const IncomingValue *k = rcv.incoming_of(name(r));
		const BulkDue due = k ? bulk_due(*k, g.holder, node, down) : BulkDue::gone;
		if (due == BulkDue::gone)
			drop(r);
		else if (due == BulkDue::missing) {
			counts.pulled_pieces++;
			rcv.all_missing(name(r));
		}
	}
	begin_ranges();
}

void ShardPulling::begin_ranges()
{
	if (q < 0)
		return;
	const uint64_t now = node.now();
	std::vector<int> can;
	bool any = false;	// a holder alive that gives it, now or later
	for (int x : node.directory.shard_holders(q)) {
		const Holder &h = holders[x];
		if (!node.layout.is_node(x) || !node.contacts.alive(x) || h.none)
			continue;
		any = true;
		can.push_back(x);
	}
	no_holder_since = any ? 0 : no_holder_since ? no_holder_since : now;
	int giving = 0;
	for (const auto &[x, h] : holders)
		giving += h.ranges > 0;
	size_t next = 0;
	auto wanted_next = [&] {
		while (next < ranges_.size() && (ranges_[next].holder >= 0 || !stored.wanted((int)next)))
			next++;
		return next < ranges_.size();
	};
	for (int x : node.ask_order(std::move(can), name_key(name(0)), [&](int x) { return holders[x].ranges ? 2 : 0; },
				    [](int) { return false; })) {
		Holder &h = holders[x];
		if (!h.ranges && giving >= link.bulk_holders())
			continue;
		while (h.ranges < shard_ranges_in_turn && asked_all(x) && stored.writing() < shard_ranges_in_turn && wanted_next()) {
			giving += h.ranges == 0;
			ask(x, (int)next++);
		}
	}
}

bool ShardPulling::written(int shard, int r)
{
	if (shard != q)
		return false;
	if (!stored.written(shard, r)) {
		begin_ranges();	// one fewer waits to be written
		return false;
	}
	log.logf("pulled shard {} ({:.2f} GiB) in {:.1f} s, from {} nodes", q, (double)stored.bytes(q) / 1073741824.0,
		 (double)(node.now() - began) / 1e9, gave.size());
	q = -1;
	stop();
	return true;
}

bool ShardPulling::failed() const
{
	return q >= 0 && no_holder_since && node.clock.reached(no_holder_since + ms_ns(node.set.failure_timeout_ms));
}

}	// namespace protocol
