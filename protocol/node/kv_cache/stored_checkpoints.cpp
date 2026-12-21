// The checkpoints this node's storage holds (stored_checkpoints.h).
#include "protocol/node/kv_cache/stored_checkpoints.h"


namespace protocol {

std::vector<CheckpointEntry> StoredCheckpoints::poll_entries(uint32_t req) const
{
	std::vector<CheckpointEntry> out;
	if (const OfRequest *h = of(req))
		for (const auto &[qs, k] : *h)
			out.push_back(CheckpointEntry{ req, qs.first, qs.second, k.written });
	return out;
}

void StoredCheckpoints::from_storage(const std::vector<StoredCheckpoint> &stored)
{
	for (const StoredCheckpoint &s : stored)
		by_request[s.request_id][{ s.shard, s.step }] = Entry{ s.t, true };
}

void StoredCheckpoints::written(uint32_t req, int32_t q, int32_t step)
{
	auto it = by_request.find(req);
	if (it == by_request.end())
		return;
	auto k = it->second.find({ q, step });
	if (k != it->second.end())
		k->second.written = true;
}

bool StoredCheckpoints::save(uint32_t req, int32_t q, int32_t step, std::vector<char> data)
{
	auto &m = by_request[req];
	if (m.count({ q, step }))
		return false;
	const bool put = store.checkpoint_put(req, q, step, std::move(data));
	if (put)
		m[{ q, step }] = Entry{ clock.now(), false };
	else
		log.logf("request {}: shard {}'s checkpoint at step {} could not be kept", req, q, step);
	if (m.empty())
		by_request.erase(req);
	return put;
}

// one read for whoever asks while it is read; in a step's turn of the storage once this node starts from it
StoredCheckpoints::Reading &StoredCheckpoints::read(uint32_t req, int32_t q, int32_t step, bool start)
{
	auto [it, fresh] = reading_.try_emplace({ req, q, step });
	if (fresh || (start && !it->second.start))
		store.checkpoint_read(req, q, step, start);
	it->second.start = it->second.start || start;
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
		log.logf("request {}: its checkpoint of shard {} at step {} cannot be read{}", req, q, step, ok ? " whole" : "");
		forget(req, q, step);
		return std::nullopt;
	}
	return rd;
}

void StoredCheckpoints::forget(uint32_t req, int32_t q, int32_t step)
{
	auto it = by_request.find(req);
	if (it == by_request.end() || !it->second.erase({ q, step }))
		return;
	store.checkpoint_drop(req, q, step);
	if (it->second.empty())
		by_request.erase(it);
}

void StoredCheckpoints::drop(uint32_t req, const CheckpointRetention &kept)
{
	auto it = by_request.find(req);
	if (it == by_request.end())
		return;
	for (auto s = it->second.begin(); s != it->second.end();) {
		if (!kept.retains(s->first.second)) {
			store.checkpoint_drop(req, s->first.first, s->first.second);
			s = it->second.erase(s);
		} else
			++s;
	}
	if (it->second.empty())
		by_request.erase(it);
}

void StoredCheckpoints::expire(const std::function<bool(uint32_t)> &known)
{
	const uint64_t life = s_ns(set.expire_s);
	for (auto it = by_request.begin(); it != by_request.end();) {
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
		it = it->second.empty() ? by_request.erase(it) : std::next(it);
	}
}

}	// namespace protocol
