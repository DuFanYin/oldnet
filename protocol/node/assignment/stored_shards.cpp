// The shards this node's storage holds (stored_shards.h).
#include "protocol/node/assignment/stored_shards.h"

#include <algorithm>

namespace protocol {

std::pair<uint64_t, size_t> StoredShards::span(int q, int r) const
{
	const uint64_t bytes = cmp.shard_bytes(q), range = link.shard_range_bytes(), offset = (uint64_t)r * range;
	return { offset, offset < bytes ? (size_t)std::min(range, bytes - offset) : 0 };
}

void StoredShards::pull_begins(int q)
{
	pull = Pull{ q, std::vector<uint8_t>((size_t)ranges(q), missing), 0, 0 };
}

void StoredShards::write(int r, std::vector<char> &&data)
{
	if (!wanted(r))
		return;
	pull.state[(size_t)r] = in_write;
	pull.writing++;
	store.shard_write(pull.q, r, span(pull.q, r).first, std::move(data));
}

bool StoredShards::written(int q, int r)
{
	if (q != pull.q || r < 0 || r >= (int)pull.state.size() || pull.state[(size_t)r] != in_write)
		return false;
	pull.state[(size_t)r] = in_store;
	pull.writing--;
	if (++pull.written < (int)pull.state.size())
		return false;
	store.shard_stored(q);
	held.insert(q);
	pull = Pull{};
	return true;
}

void StoredShards::read_for(int q, int r, const ReturnPath &from, PullItem &&w)
{
	auto [it, fresh] = reading_.try_emplace({ q, r });
	it->second.to[from].push_back(std::move(w));
	if (fresh) {
		const auto [offset, bytes] = span(q, r);
		store.shard_read(q, r, offset, bytes);
	}
}

std::optional<StoredShards::Reading> StoredShards::read_done(int q, int r)
{
	auto it = reading_.find({ q, r });
	if (it == reading_.end())
		return std::nullopt;
	Reading rd = std::move(it->second);
	reading_.erase(it);
	return rd;
}

}	// namespace protocol
