// KV cache transfer (state_transfer.h).
#include "protocol/node/kv_cache/state_transfer.h"

#include <algorithm>

using namespace base;

namespace protocol {

void StateTransfer::asks(uint64_t now, const Settings &set)
{
	t_asked_ = now;
	gap_ = std::min<uint64_t>(ms_ns(set.poll_ms), std::max<uint64_t>(ms_ns(set.ask_after_ms), gap_ * 2));
}

void StateTransfer::on_its_way(int x, int32_t step_, uint64_t until_)
{
	from = x;
	step = step_;
	until = until_;
}

void StateTransfer::transfer_ends()
{
	gap_ = 0;
	tried_.clear();
	from = -1;
	until = 0;
}

// Pieces whose giver is gone, or said it has them not, or sent none and answered no pull for gone_ms, go
// (BulkPulling::review_pieces), and the node asks again.
bool StateTransfer::coming(const KvCacheRequest &c, const NodeFacts &node) const
{
	const uint64_t now = node.now();
	if (from >= 0 && now < until && node.contacts.there(from, now) && takes_state(c, step, node))
		return true;
	for (const auto &[n, k] : c.values.all_coming())
		if (n.kind == V_STATE && takes_state(c, n.step, node))
			for (const auto &[x, i] : k.from)
				if (node.contacts.there(x, now))
					return true;
	return false;
}

// Whether it lags (another hint: it has waited a poll period for what its next step needs, and the record of a node of
// its own shard, there and ready, says that one is farther on in this attempt). Never with Settings::catch_up_hint off
bool StateTransfer::lags(const KvCacheRequest &c, const NodeFacts &node)
{
	if (!node.set.catch_up_hint || !c.state.held() || c.wait.values().empty() || !node.clock.reached(c.wait.began() + ms_ns(node.set.poll_ms)))
		return false;
	const uint64_t now = node.now();
	for (const auto &[x, p] : c.peers.all())
		if (x != node.id && node.directory[x].shard == node.shard && node.directory[x].ready && node.contacts.there(x, now) &&
		    p.attempt == c.attempt && p.usable && p.done > c.state.done())
			return true;
	return false;
}

}	// namespace protocol
