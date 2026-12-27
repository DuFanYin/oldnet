#include "protocol/transport/uplink.h"

namespace protocol {

Uplink::Place &Uplink::place(int32_t to, const Ask &a, Class of, uint64_t size, uint64_t at)
{
	const auto [it, anew] = places.try_emplace({ to, a.name });
	Place &p = it->second;
	if (anew)
		p.gone = a.off;
	if (anew || p.of != of) {
		Line &from = line(p.of), &l = line(of);
		const uint64_t turn = l.next_turn++;
		if (p.waits > 0)
			for (auto q = queued.lower_bound({ to, a.name, 0 }); q != queued.end() && std::get<0>(q->first) == to && std::get<1>(q->first) == a.name; ++q) {
				auto w = from.waits.extract({ p.turn, q->second });
				w.key() = { turn, q->second = ++l.given };
				l.waits.insert(std::move(w));
			}
		if (!anew)
			from.owed.erase({ p.turn, 0 });
		p.of = of;
		p.turn = turn;
	}
	p.size = size;
	p.used = std::max(p.used, at);
	p.asked = std::max(p.asked, at);
	return p;
}

uint32_t Uplink::give(int32_t to, const Ask &a, const Bytes &bytes, uint64_t at, const Link &asker, Class of)
{
	const auto g = gave.find({ to, a.name });
	const uint64_t crossing = times.crossing(asker);
	Place &p = place(to, a, of, std::max<uint64_t>(bytes->size(), 1), at);
	p.reads = false;
	owes(p);
	Line &l = line(of);
	uint32_t before = UINT32_MAX;
	for (uint32_t off : pieces_asked(a, (uint32_t)bytes->size(), times.window(asker))) {
		if (!a.lost && g != gave.end() && on_its_way(g->second, off, at, crossing)) {
			before = 0;
			continue;
		}
		if (const auto [it, anew] = queued.try_emplace({ to, a.name, off }); anew) {
			l.waits.emplace(Key{ p.turn, it->second = ++l.given }, Queued{ to, a.name, off, bytes, 0 });
			p.waits++;
		}
		before = std::min(before, ahead(l, p.turn));
	}
	return before;
}

void Uplink::run_on(const Queued &q, Line &l, const Key &at)
{
	const auto put = [&](const Run &r) {
		Queued parity{ q.to, q.name, r.off, q.bytes, r.count };
		const bool step = &l == &lines[(size_t)Class::step];
		const Key behind{ step && !l.waits.empty() ? l.waits.rbegin()->first.first : at.first, ++l.given };
		l.owed[behind].bytes = size_of(parity);
		l.waits.emplace(behind, std::move(parity));
	};
	Run &r = runs.try_emplace({ q.to, q.name }, Run{ q.off, 0 }).first->second;
	if (r.off + r.count * piece_bytes != q.off) {	// not the piece after the run's last: that run ends, one begins
		put(r);
		r = Run{ q.off, 0 };
	}
	if (++r.count == run_most || !queued.contains({ q.to, q.name, q.off + piece_bytes })) {
		put(r);
		runs.erase({ q.to, q.name });
	}
}

void Uplink::forget(uint64_t now, uint64_t after)
{
	for (auto g = gave.begin(); g != gave.end();) {
		std::erase_if(g->second, [&](const auto &kv) { return now > kv.second + after; });
		g = g->second.empty() ? gave.erase(g) : std::next(g);
	}
	for (auto p = places.begin(); p != places.end();)
		p = p->second.waits == 0 && now > p->second.used + times.said_still(link) ? go(p) : std::next(p);
}

}	// namespace protocol
