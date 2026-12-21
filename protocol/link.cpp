#include "protocol/link.h"

#include "protocol/pieces.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <set>


namespace protocol {

uint64_t Link::up_ns(uint64_t bytes) const
{
	return (uint64_t)((double)wire_bytes(bytes) * 8.0 / (up_mbit * 1e6) * 1e9);
}

uint64_t Link::down_ns(uint64_t bytes) const
{
	return (uint64_t)((double)wire_bytes(bytes) * 8.0 / (down_mbit * 1e6) * 1e9);
}

int Link::burst_pieces() const
{
	return std::max(1, (int)(up_mbit * 1e3 / 8 / std::max(piece_max(), 1)));
}

int Link::send_buffer_datagrams() const
{
	const double two = up_mbit * 1e6 / 8 * (double)(2 * segment_ns) / 1e9;	// bytes
	return (int)(two / (double)wire_bytes(0)) + 2;
}

int Link::bulk_holders() const
{
	return std::max(1, (int)std::ceil(down_mbit / up_mbit));
}

uint64_t Link::pulled_ns(uint64_t bytes, int holders) const
{
	const uint64_t pieces = (bytes + (uint64_t)piece_max() - 1) / (uint64_t)piece_max();
	const double mbit = std::min(down_mbit, std::max(holders, 1) * up_mbit);
	return ms_ns(2 * delay_ms) + (uint64_t)((double)(pieces * wire_bytes((uint64_t)piece_max())) * 8 / (mbit * 1e6) * 1e9);
}

uint64_t Link::shard_range_bytes() const
{
	const uint64_t trip = (uint64_t)(up_mbit * 1e6 / 8 * 2 * (delay_ms + 2 * jitter_ms) / 1e3), piece = (uint64_t)piece_max();
	return std::max<uint64_t>(64 << 10, (trip + piece - 1) / piece * piece);
}

int Link::shard_ranges(uint64_t bytes) const
{
	const uint64_t r = shard_range_bytes();
	return (int)((bytes + r - 1) / r);
}

DatagramRoom datagram_room(const Layout &layout, const Link &link, const Settings &set, uint64_t sum_token, uint64_t hand_token,
			   uint64_t head_token, uint64_t rows_token)
{
	const size_t C = (size_t)std::max(set.chunk_len, 1), D = (size_t)std::max(link.piece_max(), 1);
	const int64_t hand = hand_token ? (int64_t)pieces_in(C * hand_token, D) : 0,
		      sum = sum_token && layout.P > 1 ? (int64_t)pieces_in(C * sum_token, D) : 0;
	// the head's: the most shards a partner gives the best of (rank 0's stages: G - 1 over P, rounded up, of P shards
	// each); on the last stage the others' partial sums, of 8 bytes for each of its rows' best and its stages' shards', on
	// another stage the head's input
	const int64_t served = (int64_t)layout.head_served(layout.shard(layout.G - 1, 0)).size(),
		      head = layout.S > 1 ? std::max<int64_t>((layout.P - 1) * (int64_t)pieces_in(8 * (size_t)(1 + served), D),
							      head_token ? (int64_t)pieces_in(head_token, D) : 0)
				       : 0;
	const int64_t handoff = layout.P > 1 && layout.G > 1 ? layout.P : 0;
	const int64_t window = Downlink(link, set).window(2 * ms_ns(set.trip_ms));
	const int64_t rows = rows_token ? (int64_t)pieces_in(C * rows_token, D) : 0;
	return DatagramRoom{ hand + served + (layout.P - 1 + handoff) * sum + head + window + rows + small_datagrams,
			     link.send_buffer_datagrams() };
}

// ---- the link up

void Uplink::put(NodeNetwork &net, int dst, Msg &&m)
{
	const size_t b = m.data.size();
	enqueue(QueuedPiece{ &net, dst, std::move(m), b, {}, -1, 0 });
}

void Uplink::put_run(NodeNetwork &net, int dst, const PieceRun &r)
{
	const int n = r.count();
	if (n == 0) {	// more pieces than a value can have: none of it can go (runtime/node/budget.h refuses such a plan)
		net.log(std::format("a value of {} bytes is more than {} pieces: not sent", r.data->size(), 0xffff));
		return;
	}
	auto one = [&](PieceRun p, size_t bytes) { enqueue(QueuedPiece{ &net, dst, std::move(p), bytes, {}, -1, 0 }); };
	if (n == 1) {
		if (r.first <= 0 && r.last > 0)
			one(r, r.data->size());
		return;
	}
	for (int i = std::max(r.first, r.w ? (int)r.w->first : 0); i < std::min(r.last, n); i++) {
		if (r.w && !r.w->wants(i))
			continue;
		PieceRun p = r;
		p.first = i;
		p.last = i + 1;
		p.w = nullptr;
		p.with_parity = false;
		one(std::move(p), std::min(r.max, r.data->size() - (size_t)i * r.max));
	}
	if (r.with_parity && n > 1) {
		PieceRun p = r;
		p.first = p.last = 0;
		p.w = nullptr;
		one(std::move(p), r.parity->size());
	}
}

const PullItem *Uplink::begin(uint64_t now, const BulkId &g, int count, const PullItem *w, PullItem &left, bool *waiting)
{
	OutgoingBulk &o = going[g];
	o.count = count;
	if (w)
		o.asked = now;
	if (!w || o.queued.empty())
		return w;
	left = *w;
	for (const auto &[i, k] : o.queued)
		if (left.wants(i)) {
			const int j = i - left.first;
			left.pieces[(size_t)j / 8] &= (uint8_t)~(1u << (j % 8));
			if (waiting)
				*waiting = true;
		}
	return &left;
}

void Uplink::add(NodeNetwork &net, const BulkId &g, int dst, Msg &&m, int piece)
{
	const auto pr = push_ranks.find(g);
	const size_t b = m.data.size();
	enqueue(QueuedPiece{ &net, dst, std::move(m), b, g, piece, 1 + (pr != push_ranks.end() ? pr->second : 0) });
	OutgoingBulk &o = going[g];
	o.waiting++;
	if (piece >= 0)
		o.queued[piece]++;
}

// Where: into `queue`, behind all of its key or a lower one (lane now ahead of the rest; a pushed copy's pieces behind
// everything but the copies begun after it)
void Uplink::enqueue(QueuedPiece &&l)
{
	// a datagram each, of datagram_max bytes of data at most (a relay: a message and its header): a longer one is its
	// encoder's defect (protocol/msg.h)
	const Msg *m = std::get_if<Msg>(&l.what);
	const size_t most = (size_t)link.datagram_max + (m && m->h.type == MsgKind::relay ? (size_t)link.header_bytes : 0);
	if (l.bytes > most)
		l.net->log(std::format("WRONG: a {} of {} bytes of data to endpoint {}, more than a datagram holds ({})",
				       m ? msg_kind_name((uint16_t)m->h.type) : "value's piece", l.bytes, l.dst, most));
	if (l.key == 0)
		waiting_now += link.up_ns(l.bytes);
	if (queue.empty() || queue.back().key <= l.key) {
		queue.push_back(std::move(l));
		return;
	}
	auto at = std::upper_bound(queue.begin(), queue.end(), l.key, [](uint64_t k, const QueuedPiece &e) { return k < e.key; });
	queue.insert(at, std::move(l));
}

// one of `queue` has left it (sent, or dropped). The bytes of what was given are kept a while after they have left, for
// the pieces pulled again (expire): a checkpoint's and a KV cache's, which would cost a read or could not be had again (a
// snapshot made again is another). A shard's range, which its storage reads again at the cost of one read, goes once
// every piece of it has left to each node it is given to (the last one has, and none waits), so that the ranges a node
// holds are those it gives now (BulkGiving::give_shard_range); one given to a node that stops asking goes by expire
void Uplink::left(const QueuedPiece &l)
{
	OutgoingBulk &o = going[l.g];
	o.waiting--;
	if (l.piece >= 0) {
		o.highest_left = std::max(o.highest_left, l.piece);
		if (auto it = o.queued.find(l.piece); it != o.queued.end() && --it->second <= 0)
			o.queued.erase(it);
	} else if (std::get<1>(l.g).kind)	// a whole one
		o.highest_left = o.count - 1;
	const uint32_t request_id = std::get<0>(l.g);
	const ValueName &n = std::get<1>(l.g);
	if (n.kind != v_shard)
		return;
	for (auto it = going.lower_bound({ request_id, n, std::numeric_limits<int>::min() });
	     it != going.end() && std::get<0>(it->first) == request_id && std::get<1>(it->first) == n; ++it)
		if (it->second.waiting > 0 || it->second.highest_left < it->second.count - 1)
			return;
	given.erase({ request_id, n });
}

uint64_t Uplink::pace(uint64_t now)
{
	if (held && !queue.empty() && now > free) {	// what waited found the link idle since it was free
		counts_.link_idled++;
		counts_.link_idle_ns += now - free;
	}
	const uint64_t ahead = now + segment_ns;
	auto off = [&](const QueuedPiece &l) {	// it leaves the queue for the link
		const uint64_t t = link.up_ns(l.bytes);
		free = std::max(free, now) + t;
		if (l.key == 0)
			waiting_now -= std::min(waiting_now, t);
		else
			left(l);
	};
	// the next is of the same value's run, to the same endpoint from the same one, its next piece
	auto joins = [&](const PieceRun &r, const QueuedPiece &l, const QueuedPiece &e) {
		const PieceRun *f = std::get_if<PieceRun>(&e.what);
		return f && e.net == l.net && e.dst == l.dst && e.key == l.key && f->data == r.data && !r.with_parity &&
		       !f->with_parity && f->first == r.last && r.last > r.first;
	};
	while (!queue.empty() && std::max(free, now) < ahead) {
		QueuedPiece l = std::move(queue.front());
		queue.pop_front();
		off(l);
		if (Msg *m = std::get_if<Msg>(&l.what))
			l.net->datagram(l.dst, std::move(*m));
		else {
			PieceRun &r = std::get<PieceRun>(l.what);
			while (!queue.empty() && std::max(free, now) < ahead && joins(r, l, queue.front())) {
				off(queue.front());
				r.last = std::get<PieceRun>(queue.front().what).last;
				queue.pop_front();
			}
			l.net->pieces_to(l.dst, r);
		}
		if (l.key)
			going[l.g].until = free;
	}
	held = !queue.empty();
	if (!queue.empty() && (wake <= now || free < wake)) {
		wake = std::max(free > segment_ns / 2 ? free - segment_ns / 2 : free, now + 1);
		return wake;
	}
	return 0;
}

bool Uplink::in_flight(uint64_t now, const BulkId &g) const
{
	auto it = going.find(g);
	return it != going.end() && (it->second.waiting > 0 || now < it->second.until);
}

uint64_t Uplink::until(uint64_t now, const BulkId &g, bool read) const
{
	uint64_t t = std::max(free, now), last = 0;
	for (const QueuedPiece &l : queue) {
		t += link.up_ns(l.bytes);
		if (l.g == g)
			last = t;
	}
	auto it = going.find(g);
	if (it != going.end() && it->second.waiting > 0)
		return last;
	if (read)
		return t;
	return it != going.end() ? it->second.until : now;
}

const Uplink::OutgoingBulk *Uplink::going_of(const BulkId &g) const
{
	auto it = going.find(g);
	return it != going.end() ? &it->second : nullptr;
}

std::set<std::tuple<uint32_t, int32_t, int32_t>> Uplink::checkpoints_given(uint64_t now, uint64_t after) const
{
	std::set<std::tuple<uint32_t, int32_t, int32_t>> out;
	for (const auto &[g, b] : going)
		if (const auto &[r, n, to] = g; n.kind == v_checkpoint && b.lately(now, after))
			out.insert({ r, n.at, n.step });
	return out;
}

std::set<int32_t> Uplink::checkpoints_given(uint32_t request_id, int32_t shard, uint64_t now, uint64_t after) const
{
	ValueName least;
	least.kind = v_checkpoint;
	least.at = shard;
	least.step = INT32_MIN;
	std::set<int32_t> out;
	for (auto it = going.lower_bound({ request_id, least, INT32_MIN }); it != going.end(); ++it) {
		const auto &[r, n, to] = it->first;
		if (r != request_id || n.kind != v_checkpoint || n.at != shard)
			break;
		if (it->second.lately(now, after))
			out.insert(n.step);
	}
	return out;
}

void Uplink::unsend(uint32_t request_id, const CheckpointRetention &kept)
{
	std::erase_if(queue, [&](const QueuedPiece &l) {
		const ValueName &n = std::get<1>(l.g);
		if (l.key == 0 || std::get<0>(l.g) != request_id || n.kind != v_checkpoint || kept.retains(n.step))
			return false;
		left(l);
		return true;
	});
}

std::shared_ptr<const std::vector<char>> Uplink::bytes(uint32_t request_id, const ValueName &n) const
{
	auto it = given.find({ request_id, n });
	return it != given.end() ? it->second : nullptr;
}

int Uplink::holds(uint8_t kind) const
{
	return (int)std::count_if(given.begin(), given.end(), [&](const auto &g) { return g.first.second.kind == kind; });
}

void Uplink::hold_given(uint32_t request_id, const ValueName &n, std::shared_ptr<const std::vector<char>> data)
{
	given[{ request_id, n }] = std::move(data);
}

void Uplink::forget_checkpoints(uint32_t request_id, const CheckpointRetention &kept)
{
	std::erase_if(given, [&](const auto &g) {
		return g.first.first == request_id && g.first.second.kind == v_checkpoint && !kept.retains(g.first.second.step);
	});
}

// In flight: those given are no longer in flight once they have left the link up; their bytes stay `after` more,
// for the pieces pulled again
void Uplink::expire(uint64_t now, uint64_t after)
{
	std::set<std::pair<uint32_t, ValueName>> still;	// given lately: their bytes stay
	for (const auto &[g, o] : going)
		if (o.lately(now, after))
			still.insert({ std::get<0>(g), std::get<1>(g) });
	std::erase_if(given, [&](const auto &g) { return !still.count(g.first); });
	std::erase_if(going, [&](const auto &g) { return !g.second.lately(now, after); });
}

// ---- the link down

int Downlink::window(uint64_t trip) const
{
	return std::max(link.burst_pieces(), (int)((double)(trip + ms_ns(1)) / (double)link.down_ns((uint64_t)link.piece_max())));
}

uint64_t Downlink::trip_of(int x) const
{
	auto it = trips.find(x);
	return it != trips.end() ? it->second : ms_ns(1);
}

uint64_t Downlink::answer_time(int x) const
{
	auto it = lasts.find(x);
	return it != lasts.end() ? it->second : 2 * ms_ns(set.trip_ms);
}

void Downlink::timed(int x, uint64_t trip)
{
	auto [t, fresh] = trips.try_emplace(x, trip);
	t->second = std::min(t->second, trip);
	lasts[x] = trip;
}

}	// namespace protocol
