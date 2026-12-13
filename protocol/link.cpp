#include "protocol/link.h"

#include <algorithm>
#include <set>

uint64_t link_ns(const Layout &lay, uint64_t bytes)
{
	return (uint64_t)((bytes + sizeof(MsgHeader)) * 8.0 / (lay.link_mbit * 1e6) * 1e9);
}

int burst_pieces(const Layout &lay)
{
	return std::max(1, (int)(lay.link_mbit * 1e3 / 8 / std::max(lay.datagram_max, 1)));
}

// ---- the link up

const Want *Uplink::begin(uint64_t now, const Giving &g, int count, const Want *w, Want &left, bool *waiting)
{
	Going &o = going[g];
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

void Uplink::add(const Giving &g, int dst, Msg &&m, bool reliable, int piece)
{
	const auto pr = push_ranks.find(g);
	enqueue(Queued{ g, dst, std::move(m), reliable, piece, pr != push_ranks.end() ? pr->second : 0 });
	Going &o = going[g];
	o.waiting++;
	if (piece >= 0)
		o.queued[piece]++;
}

// C1: into `queue`: behind all of its rank or a lower one (a pushed copy's pieces behind everything but the copies
// begun after it)
void Uplink::enqueue(Queued &&l)
{
	if (queue.empty() || queue.back().rank <= l.rank) {
		queue.push_back(std::move(l));
		return;
	}
	auto at = std::upper_bound(queue.begin(), queue.end(), l.rank, [](uint64_t r, const Queued &e) { return r < e.rank; });
	queue.insert(at, std::move(l));
}

// one of `queue` has left it (sent, or dropped)
void Uplink::left(const Queued &l)
{
	Going &o = going[l.g];
	o.waiting--;
	if (l.piece >= 0) {
		o.top = std::max(o.top, l.piece);
		if (auto it = o.queued.find(l.piece); it != o.queued.end() && --it->second <= 0)
			o.queued.erase(it);
	} else if (std::get<1>(l.g).kind)	// a whole one
		o.top = o.count - 1;
}

uint64_t Uplink::pace(uint64_t now, const std::function<void(int, Msg &&)> &reliable,
		      const std::function<void(int, std::vector<Msg> &&)> &datagrams)
{
	if (!queue.empty() && free <= now) {
		const uint64_t end = now + lay.ns(1);
		uint64_t t = now;
		while (!queue.empty() && t < end) {
			const int dst = queue.front().dst;
			if (queue.front().reliable) {
				Queued a = std::move(queue.front());
				queue.pop_front();
				t += ns(a.m.data.size());
				left(a);
				reliable(dst, std::move(a.m));
				going[a.g].until = free;
				continue;
			}
			std::vector<Msg> ps;
			std::vector<Giving> gs;
			while (!queue.empty() && t < end && queue.front().dst == dst && !queue.front().reliable) {
				t += ns(queue.front().m.data.size());
				left(queue.front());
				ps.push_back(std::move(queue.front().m));
				gs.push_back(queue.front().g);
				queue.pop_front();
			}
			datagrams(dst, std::move(ps));
			for (const Giving &g : gs)
				going[g].until = free;
		}
	}
	if (!queue.empty() && (wake <= now || free < wake)) {
		wake = std::max(free, now + 1);
		return wake;
	}
	return 0;
}

bool Uplink::on_its_way(uint64_t now, const Giving &g) const
{
	auto it = going.find(g);
	return it != going.end() && (it->second.waiting > 0 || now < it->second.until);
}

uint64_t Uplink::until(uint64_t now, const Giving &g, bool read) const
{
	uint64_t t = std::max(free, now), last = 0;
	for (const Queued &l : queue) {
		t += ns(l.m.data.size());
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

const Uplink::Going *Uplink::going_of(const Giving &g) const
{
	auto it = going.find(g);
	return it != going.end() ? &it->second : nullptr;
}

void Uplink::unsend(uint32_t req_id, int32_t below)
{
	std::erase_if(queue, [&](const Queued &l) {
		const Name &n = std::get<1>(l.g);
		if (std::get<0>(l.g) != req_id || n.kind != V_CHECKPOINT || n.step >= below)
			return false;
		left(l);
		return true;
	});
}

std::shared_ptr<const std::vector<char>> Uplink::bytes(uint32_t req_id, const Name &n) const
{
	auto it = given.find({ req_id, n });
	return it != given.end() ? it->second : nullptr;
}

void Uplink::keep(uint32_t req_id, const Name &n, std::shared_ptr<const std::vector<char>> data)
{
	given[{ req_id, n }] = std::move(data);
}

void Uplink::forget_checkpoints(uint32_t req_id, int32_t below)
{
	std::erase_if(given, [&](const auto &g) {
		return g.first.first == req_id && g.first.second.kind == V_CHECKPOINT && g.first.second.step < below;
	});
}

// D3: those given are no longer on their way once they have left the link up; their bytes stay `after` more, for the
// pieces pulled again
void Uplink::expire(uint64_t now, uint64_t after)
{
	std::set<std::pair<uint32_t, Name>> still;	// given lately: their bytes stay
	for (const auto &[g, o] : going)
		if (o.waiting > 0 || now < o.until + after)
			still.insert({ std::get<0>(g), std::get<1>(g) });
	std::erase_if(given, [&](const auto &g) { return !still.count(g.first); });
	std::erase_if(going, [&](const auto &g) { return g.second.waiting <= 0 && now >= g.second.until + after; });
}

// ---- the link down

int Downlink::window(uint64_t trip) const
{
	return std::max(burst_pieces(lay), (int)((double)(trip + lay.ns(1)) / (double)link_ns(lay, (uint64_t)lay.datagram_max)));
}

uint64_t Downlink::trip_of(int x) const
{
	auto it = trips.find(x);
	return it != trips.end() ? it->second : lay.ns(1);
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
