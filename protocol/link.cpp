#include "protocol/link.h"

#include <algorithm>
#include <set>


namespace protocol {

device::NetworkSpec Link::spec() const
{
	return { .up_mbit = up_mbit, .down_mbit = down_mbit, .delay_ms = delay_ms, .datagram_max = datagram_max,
		 .header_bytes = (int)sizeof(MsgHeader), .core = core };
}

uint64_t Link::up_ns(uint64_t bytes) const
{
	return (uint64_t)((bytes + sizeof(MsgHeader)) * 8.0 / (up_mbit * 1e6) * 1e9);
}

uint64_t Link::down_ns(uint64_t bytes) const
{
	return (uint64_t)((bytes + sizeof(MsgHeader)) * 8.0 / (down_mbit * 1e6) * 1e9);
}

int Link::burst_pieces() const
{
	return std::max(1, (int)(up_mbit * 1e3 / 8 / std::max(datagram_max, 1)));
}

// ---- the link up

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

void Uplink::add(const BulkId &g, int dst, Msg &&m, bool reliable, int piece)
{
	const auto pr = push_ranks.find(g);
	enqueue(QueuedPiece{ g, dst, std::move(m), reliable, piece, pr != push_ranks.end() ? pr->second : 0 });
	OutgoingBulk &o = going[g];
	o.waiting++;
	if (piece >= 0)
		o.queued[piece]++;
}

// Where: into `queue`: behind all of its rank or a lower one (a pushed copy's pieces behind everything but the
// copies begun after it)
void Uplink::enqueue(QueuedPiece &&l)
{
	if (queue.empty() || queue.back().rank <= l.rank) {
		queue.push_back(std::move(l));
		return;
	}
	auto at = std::upper_bound(queue.begin(), queue.end(), l.rank, [](uint64_t r, const QueuedPiece &e) { return r < e.rank; });
	queue.insert(at, std::move(l));
}

// one of `queue` has left it (sent, or dropped)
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
}

uint64_t Uplink::pace(uint64_t now, const std::function<void(int, Msg &&)> &reliable,
		      const std::function<void(int, std::vector<Msg> &&)> &datagrams)
{
	if (!queue.empty() && free <= now) {
		const uint64_t end = now + ms_ns(1);
		uint64_t t = now;
		while (!queue.empty() && t < end) {
			const int dst = queue.front().dst;
			if (queue.front().reliable) {
				QueuedPiece a = std::move(queue.front());
				queue.pop_front();
				t += link.up_ns(a.m.data.size());
				left(a);
				reliable(dst, std::move(a.m));
				going[a.g].until = free;
				continue;
			}
			std::vector<Msg> ps;
			std::vector<BulkId> gs;
			while (!queue.empty() && t < end && queue.front().dst == dst && !queue.front().reliable) {
				t += link.up_ns(queue.front().m.data.size());
				left(queue.front());
				ps.push_back(std::move(queue.front().m));
				gs.push_back(queue.front().g);
				queue.pop_front();
			}
			datagrams(dst, std::move(ps));
			for (const BulkId &g : gs)
				going[g].until = free;
		}
	}
	if (!queue.empty() && (wake <= now || free < wake)) {
		wake = std::max(free, now + 1);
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
		t += link.up_ns(l.m.data.size());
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
		if (std::get<0>(l.g) != request_id || n.kind != v_checkpoint || kept.retains(n.step))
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
	return std::max(link.burst_pieces(), (int)((double)(trip + ms_ns(1)) / (double)link.down_ns((uint64_t)link.datagram_max)));
}

uint64_t Downlink::trip_of(int x) const
{
	auto it = trips.find(x);
	return it != trips.end() ? it->second : ms_ns(1);
}

uint64_t Downlink::last_trip(int x) const
{
	auto it = lasts.find(x);
	return it != lasts.end() ? it->second : 0;
}

void Downlink::timed(int x, uint64_t trip)
{
	auto [t, fresh] = trips.try_emplace(x, trip);
	t->second = std::min(t->second, trip);
	lasts[x] = trip;
}

}	// namespace protocol
