// KV cache transfer (kv_cache_transfer.h).
#include "protocol/node/kv_cache/kv_cache_transfer.h"

#include <algorithm>


namespace protocol {

void KvCacheTransfer::asks(uint64_t now, const Settings &set)
{
	t_asked_ = now;
	gap_ = std::min<uint64_t>(ms_ns(set.poll_ms), std::max<uint64_t>(ms_ns(set.ask_after_ms), gap_ * 2));
}

void KvCacheTransfer::in_flight(int x, int32_t step_, uint64_t until_)
{
	from = x;
	step = step_;
	until = until_;
}

void KvCacheTransfer::transfer_ends()
{
	gap_ = 0;
	tried_.clear();
	from = -1;
	until = 0;
}

// Pieces whose giver has failed, or said it has them not, or sent none and answered no pull for failure_timeout_ms, go
// (BulkPulling::review_pieces), and the node asks again.
bool KvCacheTransfer::in_flight(const KvCacheRequest &c, const NodeContext &node) const
{
	const uint64_t now = node.now();
	if (from >= 0 && now < until && node.contacts.alive(from, now) && takes_kv_cache(c, step, node))
		return true;
	for (const auto &[n, k] : c.values.all_incoming())
		if (n.kind == v_kv_cache && takes_kv_cache(c, n.step, node))
			for (const auto &[x, i] : k.from)
				if (node.contacts.alive(x, now))
					return true;
	return false;
}

// Whether it lags (another hint: it has waited a poll period for what its next step needs, and the record of a node of
// its own shard, there and ready, says that one is farther on in this attempt). Never with Settings::catch_up_hint off
bool KvCacheTransfer::lags(const KvCacheRequest &c, const NodeContext &node)
{
	if (!node.set.catch_up_hint || !c.kv_cache.held() || c.wait.values().empty() || !node.clock.reached(c.wait.began() + ms_ns(node.set.poll_ms)))
		return false;
	const uint64_t now = node.now();
	for (const auto &[x, p] : c.peers.all())
		if (x != node.id && node.directory[x].shard == node.shard && node.directory[x].ready && node.contacts.alive(x, now) &&
		    p.attempt == c.attempt && p.can_progress && p.done > c.kv_cache.done())
			return true;
	return false;
}

}	// namespace protocol
