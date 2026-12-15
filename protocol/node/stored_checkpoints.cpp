// The checkpoints this node's storage holds (stored_checkpoints.h).
#include "protocol/node/stored_checkpoints.h"

using namespace base;

namespace protocol {

std::vector<CheckpointEntry> StoredCheckpoints::said(uint32_t req) const
{
	std::vector<CheckpointEntry> out;
	if (const Held *h = of(req))
		for (const auto &[qs, k] : *h)
			out.push_back(CheckpointEntry{ req, qs.first, qs.second, k.written });
	return out;
}

bool StoredCheckpoints::given_coming(const BulkId &g) const
{
	const auto &[r, n, x] = g;
	auto rd = n.kind == V_CHECKPOINT ? reading_.find({ r, n.at, n.step }) : reading_.end();
	if (rd != reading_.end())
		for (const auto &[k, w] : rd->second.to)
			if (k.src == x)
				return true;
	return transport.up.on_its_way(clock.now(), g);
}

uint64_t StoredCheckpoints::given_until(const BulkId &g) const
{
	const auto &[r, n, x] = g;
	return transport.up.until(clock.now(), g, n.kind == V_CHECKPOINT && reading_.count({ r, n.at, n.step }));
}

bool StoredCheckpoints::give(const MsgHeader &h, const PullItem &w, const ReturnPath &from, bool *waiting)
{
	const int src = from.src;
	const ValueName &n = w.name;
	if (!holds(h.req_id, n.at, n.step))
		return false;
	if (w.how == WANT_THESE || !given_coming({ h.req_id, n, src })) {
		PullItem all = w;
		if (all.how != WANT_THESE)
			all.how = WANT_ALL;
		if (auto g = transport.up.bytes(h.req_id, n)) {
			answer(h, n.at, n.step, from, *g, all, waiting);
			transport.pace();
		} else
			read_for(h.req_id, n.at, n.step, from, std::move(all));
	}
	return true;
}

void StoredCheckpoints::answer(const MsgHeader &h, int32_t q, int32_t step, const ReturnPath &asker, const std::vector<char> &data,
			       const PullItem &w, bool *waiting)
{
	MsgHeader a = h;
	set_name(a, ValueName{ V_CHECKPOINT, 0, q, step });
	const size_t bytes = transport.send_given({ h.req_id, ValueName{ V_CHECKPOINT, 0, q, step }, asker.src }, asker.via, a, data,
						  w.how == WANT_THESE ? &w : nullptr, waiting);
	counts.checkpoints_answered++;
	counts.checkpoints_answered_bytes += bytes;
}

void StoredCheckpoints::from_storage(const std::vector<StoredCheckpoint> &stored)
{
	for (const StoredCheckpoint &s : stored)
		held[s.req_id][{ s.shard, s.step }] = HeldCheckpoint{ s.t, true };
}

void StoredCheckpoints::written(uint32_t req, int32_t q, int32_t step)
{
	auto it = held.find(req);
	if (it == held.end())
		return;
	auto k = it->second.find({ q, step });
	if (k != it->second.end())
		k->second.written = true;
}

void StoredCheckpoints::keep(uint32_t req, int32_t q, int32_t step, std::vector<char> data)
{
	auto &m = held[req];
	if (m.count({ q, step }))
		return;
	if (store.checkpoint_put(req, q, step, std::move(data)))
		m[{ q, step }] = HeldCheckpoint{ clock.now(), false };
	else
		log.logf("request %u: shard %d's checkpoint at step %d could not be kept", req, q, step);
	if (m.empty())
		held.erase(req);
}

StoredCheckpoints::Reading &StoredCheckpoints::read(uint32_t req, int32_t q, int32_t step)
{
	auto [it, fresh] = reading_.try_emplace({ req, q, step });
	if (fresh)
		store.checkpoint_read(req, q, step);
	return it->second;
}

std::optional<StoredCheckpoints::Reading> StoredCheckpoints::read_done(uint32_t req, int32_t q, int32_t step, bool ok,
									 const std::vector<char> &data)
{
	auto r = reading_.find({ req, q, step });
	if (r == reading_.end())
		return std::nullopt;
	Reading rd = std::move(r->second);
	reading_.erase(r);
	if (!ok || !snapshot_whole(data)) {
		log.logf("request %u: its checkpoint of shard %d at step %d cannot be read%s", req, q, step, ok ? " whole" : "");
		forget(req, q, step);
		return std::nullopt;
	}
	return rd;
}

void StoredCheckpoints::forget(uint32_t req, int32_t q, int32_t step)
{
	auto it = held.find(req);
	if (it == held.end() || !it->second.erase({ q, step }))
		return;
	store.checkpoint_drop(req, q, step);
	if (it->second.empty())
		held.erase(it);
}

void StoredCheckpoints::drop_below(uint32_t req, int32_t below)
{
	transport.up.unsend(req, below);
	transport.up.forget_checkpoints(req, below);
	auto it = held.find(req);
	if (it == held.end())
		return;
	for (auto s = it->second.begin(); s != it->second.end();) {
		if (s->first.second < below) {
			store.checkpoint_drop(req, s->first.first, s->first.second);
			s = it->second.erase(s);
		} else
			++s;
	}
	if (it->second.empty())
		held.erase(it);
}

void StoredCheckpoints::drop_shard(int32_t q)
{
	for (auto it = held.begin(); it != held.end();) {
		for (auto s = it->second.begin(); s != it->second.end();) {
			if (s->first.first == q) {
				store.checkpoint_drop(it->first, q, s->first.second);
				s = it->second.erase(s);
			} else
				++s;
		}
		it = it->second.empty() ? held.erase(it) : std::next(it);
	}
}

void StoredCheckpoints::expire(const std::function<bool(uint32_t)> &known)
{
	transport.up.expire(clock.now(), ms_ns(set.ask_after_ms));
	const uint64_t life = s_ns(set.expire_s);
	for (auto it = held.begin(); it != held.end();) {
		if (known(it->first)) {
			++it;
			continue;
		}
		for (auto s = it->second.begin(); s != it->second.end();) {
			if (clock.now() - s->second.t > life) {
				store.checkpoint_drop(it->first, s->first.first, s->first.second);
				s = it->second.erase(s);
			} else
				++s;
		}
		it = it->second.empty() ? held.erase(it) : std::next(it);
	}
}

}	// namespace protocol
