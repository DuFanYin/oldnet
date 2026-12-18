// The checkpoints this node's storage holds (stored_checkpoints.h).
#include "protocol/node/kv_cache/stored_checkpoints.h"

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

bool StoredCheckpoints::keep(uint32_t req, int32_t q, int32_t step, std::vector<char> data)
{
	auto &m = held[req];
	if (m.count({ q, step }))
		return false;
	const bool put = store.checkpoint_put(req, q, step, std::move(data));
	if (put)
		m[{ q, step }] = HeldCheckpoint{ clock.now(), false };
	else
		log.logf("request %u: shard %d's checkpoint at step %d could not be kept", req, q, step);
	if (m.empty())
		held.erase(req);
	return put;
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

void StoredCheckpoints::drop(uint32_t req, const CheckpointsKept &kept)
{
	auto it = held.find(req);
	if (it == held.end())
		return;
	for (auto s = it->second.begin(); s != it->second.end();) {
		if (!kept.keeps(s->first.second)) {
			store.checkpoint_drop(req, s->first.first, s->first.second);
			s = it->second.erase(s);
		} else
			++s;
	}
	if (it->second.empty())
		held.erase(it);
}

void StoredCheckpoints::expire(const std::function<bool(uint32_t)> &known)
{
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
