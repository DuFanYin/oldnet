#include "protocol/transport/uplink.h"

namespace protocol {

void Uplink::give(int32_t to, const Ask &a, const Bytes &bytes, uint64_t echo, uint64_t now, const Link &asker, bool spare)
{
	std::deque<Queued> &box = !of_no_step(a.name) ? outbox : spare ? spare_outbox : bulk_outbox;
	const auto g = gave.find({ to, a.name });
	const uint64_t crossing = times.crossing(asker);
	for (uint32_t off : pieces_asked(a, (uint32_t)bytes->size(), times.window(asker))) {
		if (g != gave.end())
			if (auto s = g->second.find(off); s != g->second.end() && (s->second.stamp == 0 || s->second.stamp > echo) && now < s->second.left + crossing)
				continue;
		if (queued.insert({ to, a.name, off }).second)
			box.push_back(Queued{ to, a.name, off, bytes, 0 });
	}
}

void Uplink::run_on(const Queued &q, std::deque<Queued> &box)
{
	Run &r = runs.try_emplace({ q.to, q.name }, Run{ q.off, 0 }).first->second;
	if (r.off + r.count * piece_bytes != q.off) {	// it follows another piece than the run's last: that run ends, one begins
		box.push_back(Queued{ q.to, q.name, r.off, q.bytes, r.count });
		r = Run{ q.off, 0 };
	}
	if (++r.count == run_most || !queued.contains({ q.to, q.name, q.off + piece_bytes })) {
		box.push_back(Queued{ q.to, q.name, r.off, q.bytes, r.count });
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
