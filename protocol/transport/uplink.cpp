#include "protocol/transport/uplink.h"

namespace protocol {

uint32_t Uplink::give(int32_t to, const Ask &a, const Bytes &bytes, uint64_t echo, uint64_t at, const Link &asker, Class of, Place *kept)
{
	const auto g = gave.find({ to, a.name });
	const uint64_t crossing = times.crossing(asker);
	uint32_t before = UINT32_MAX;
	for (uint32_t off : pieces_asked(a, (uint32_t)bytes->size(), times.window(asker))) {
		if (g != gave.end() && on_its_way(g->second, off, echo, at, crossing)) {
			before = 0;
			continue;
		}
		const auto [it, anew] = queued.try_emplace({ to, a.name, off });
		Where &w = it->second;
		if (anew || w.of > of) {
			Queued q{ to, a.name, off, bytes, 0 };
			const uint32_t size = size_of(q);
			if (!anew)
				line(w.of).waits.erase(w.at);
			if (kept && size <= kept->bytes) {
				w = Where{ of, kept->at };
				kept->at += size;
				kept->bytes -= size;
				line(of).waits.emplace(w.at, std::move(q));
			} else
				w = Where{ of, put(line(of), std::move(q)) };
		}
		before = std::min(before, ahead(w.of, w.at));
	}
	return before;
}

void Uplink::run_on(const Queued &q, Line &l)
{
	Run &r = runs.try_emplace({ q.to, q.name }, Run{ q.off, 0 }).first->second;
	if (r.off + r.count * piece_bytes != q.off) {	// it follows another piece than the run's last: that run ends, one begins
		put(l, Queued{ q.to, q.name, r.off, q.bytes, r.count });
		r = Run{ q.off, 0 };
	}
	if (++r.count == run_most || !queued.contains({ q.to, q.name, q.off + piece_bytes })) {
		put(l, Queued{ q.to, q.name, r.off, q.bytes, r.count });
		runs.erase({ q.to, q.name });
	}
}

void Uplink::forget(uint64_t now, uint64_t after)
{
	for (auto g = gave.begin(); g != gave.end();) {
		std::erase_if(g->second, [&](const auto &kv) { return now > kv.second.left + after; });
		g = g->second.empty() ? gave.erase(g) : std::next(g);
	}
}

}	// namespace protocol
