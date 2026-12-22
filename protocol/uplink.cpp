#include "protocol/uplink.h"

namespace protocol {

void Uplink::give(int32_t to, const Ask &a, const std::vector<char> &bytes, uint64_t echo, uint64_t now, const Link &asker)
void Uplink::give(int32_t to, const Ask &a, const Bytes &bytes, uint64_t echo, uint64_t now, const Link &asker, uint32_t precedence)
{
	const auto g = gave.find({ to, a.name });
	const uint64_t crossing = times.crossing(asker);
	for (uint32_t off : pieces_asked(a, (uint32_t)bytes->size(), times.window(asker))) {
		if (g != gave.end())
			if (auto s = g->second.find(off); s != g->second.end() && s->second.stamp > echo && now < s->second.left + crossing)
				continue;
		if (queued.insert({ to, a.name, off }).second)
			(a.name.kind == Kind::snapshot || a.name.kind == Kind::weights ? bulk_outbox : outbox).push_back(Queued{ to, piece_at(a.name, bytes, off) });
			(a.name.kind == Kind::snapshot || a.name.kind == Kind::weights ? bulk_outbox : outbox).push_back(Queued{ to, a.name, off, bytes, 0, precedence });
	}
}

void Uplink::run_on(const Queued &q, std::deque<Queued> &box)
{
	Run &r = runs.try_emplace({ q.to, q.name }, Run{ q.off, 0 }).first->second;
	if (r.off + r.count * piece_bytes != q.off) {	// it follows another piece than the run's last: that run ends, one begins
		box.push_back(Queued{ q.to, q.name, r.off, q.bytes, r.count, q.precedence });
		r = Run{ q.off, 0 };
	}
	if (++r.count == run_most || !queued.contains({ q.to, q.name, q.off + piece_bytes })) {
		box.push_back(Queued{ q.to, q.name, r.off, q.bytes, r.count, q.precedence });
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
