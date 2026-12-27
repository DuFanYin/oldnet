#include "protocol/evidence/roster.h"

#include <algorithm>
#include <utility>

namespace protocol {

bool Roster::own(const Life &life, int32_t shard, const OffLayout &storage, const std::vector<int32_t> &holds)
{
	std::vector<int32_t> left;
	for (int32_t q : holds)
		if (left.size() < left_most && q != shard && q != env.layout.home(env.id) && std::find(left.begin(), left.end(), q) == left.end())
			left.push_back(q);
	std::sort(left.begin(), left.end());
	Listing e{ env.id, life, own_.seq, shard, storage, std::move(left) };
	const bool first = own_.node != env.id;
	if (!first && (e.shard != own_.shard || e.storage != own_.storage || e.left != own_.left))
		e.seq++;
	if (!first && e == own_)
		return false;
	own_ = std::move(e);
	kept_ = kept_ || !as_layout(own_);
	if (kept_)
		put(own_);
	return true;
}

void Roster::put(const Listing &e)
{
	Kept &k = entries_[e.node];
	if (k.changed != 0) {
		digest_ ^= k.digest;
		latest_.erase(k.changed);
	}
	k.entry = e;
	k.digest = listing_digest(e);
	k.changed = ++changes_;
	digest_ ^= k.digest;
	latest_.emplace(k.changed, e.node);
	// For its own entry the placement gets what it holds, as for any node, but its home as its shard: it asks
	// nothing of itself, and its place among those that ask is the one its home gives it.
	placement.said(e.node, e.node == env.id ? env.layout.home(env.id) : e.shard, e.left, e.storage.besides());
}

bool Roster::more(const Peer &p) const
{
	if (p.top < changes_)
		return true;
	auto it = latest_.upper_bound(p.same);
	return it != latest_.end() && it->first < p.down;
}

bool Roster::heard(const Datagram &d, const Life &mine, uint64_t now)
{
	if (!env.layout.is_node(d.from))
		return false;
	Peer &p = nodes_[(size_t)d.from];
	if (!p.met) {
		p.life = d.stamp.life;
		p.met = true;
	} else if (d.stamp.life != p.life) {
		if (d.stamp.life < p.life)
			return false;	// from an earlier process: it says nothing of the roster its node has now
		p = Peer{ d.stamp.life };	// a new process: its roster began empty
		p.met = true;
	}
	if (p.down == 0) {	// nothing told yet: start from the latest
		p.top = changes_;
		p.down = changes_ + 1;
	}
	// Take its entries, each if later than the one kept for its node. The peer has these already, so they are not
	// owed to it: if it was told every change up to here, it still is.
	const bool level = p.top == changes_;
	bool own = false;
	uint32_t above = 0;
	for (const Listing &e : d.entries) {
		if (!env.layout.is_node(e.node))
			continue;
		if (e.node == env.id) {
			own = true;
			if (e.life != own_.life) {
				if (!other_ || e.life > *other_)
					other_ = e.life;
			} else if (e != own_ && e.seq >= own_.seq)
				above = std::max(above, e.seq + 1);
		} else if (auto it = entries_.find(e.node); it == entries_.end() || e.later_than(it->second.entry))
			put(e);
	}
	if (level)
		p.top = changes_;
	// An entry for this node itself, kept by another. This node's entry is made from what the node is, never taken
	// from another. From here on it keeps its own in the roster, so that the other, if earlier, is replaced; if the
	// other is of this life, differs and is not earlier, its own gets a higher seq; if it is of another life, the
	// node is told (other_life) and takes a later life if that one is not earlier.
	if (own && own_.node == env.id && (!kept_ || above > own_.seq)) {
		own_.seq = std::max(own_.seq, above);
		kept_ = true;
		put(own_);
	}
	if (p.stamp != 0 && d.echo.life == mine && d.echo.t >= p.stamp)
		p.heard = true;
	if (d.roster == digest_) {
		p.same = p.top = changes_;
		p.down = changes_ + 1;
		p.stamp = 0;
		p.due = false;
		return false;
	}
	const bool unheard = p.stamp != 0 && !p.heard;	// the last batch it was told has not been echoed
	if (unheard ? now - p.at >= again : more(p))
		return p.due = true;
	if (!d.entries.empty())	// it told entries and the rosters still differ: answering keeps it going
		return p.due = true;
	if (unheard)
		return false;
	// Nothing to tell it, and it told nothing: it has what this node lacks. It is sent the digest alone, at most
	// once per answer time, so that it tells.
	if (p.said != 0 && now - p.said < again)
		return false;
	p.said = now;
	return p.due = true;
}

std::vector<Listing> Roster::tell(int32_t to, size_t room, uint64_t now, bool there)
{
	if (!env.layout.is_node(to))
		return {};	// a requester (it keeps no roster)
	Peer &p = nodes_[(size_t)to];
	const bool due = std::exchange(p.due, false);
	if (p.same == changes_ || !(due || there))
		return {};
	if (p.down == 0) {
		p.top = changes_;
		p.down = changes_ + 1;
	}
	if (p.open) {	// the last batch never went: as if not given
		p.top = p.was_top;
		p.down = p.was_down;
	} else if (p.stamp != 0 && !p.heard) {
		if (now - p.at < again)
			return {};	// the last batch is still in flight
		p.top = p.was_top;	// the last batch was lost: tell it again
		p.down = p.was_down;
	}
	const uint64_t top = p.top, down = p.down;
	std::vector<Listing> out;
	const auto fits = [&](const Listing &e) {
		const size_t n = listing_bytes(e) + (out.empty() ? 1 : 0);
		if (n > room || out.size() >= listings_most)
			return false;
		room -= n;
		out.push_back(e);
		return true;
	};
	// First the entries changed since it was last told, earliest first; then the earlier ones, latest first, back
	// to what it had when the two were equal.
	auto up = latest_.upper_bound(p.top);
	for (; up != latest_.end() && fits(entries_.at(up->second).entry); ++up)
		p.top = up->first;
	if (up == latest_.end())
		for (auto it = latest_.lower_bound(p.down); it != latest_.begin();) {
			--it;
			if (it->first <= p.same || !fits(entries_.at(it->second).entry))
				break;
			p.down = it->first;
		}
	if (!out.empty()) {
		p.was_top = top;
		p.was_down = down;
		p.open = true;
	}
	return out;
}

void Roster::told(int32_t to, uint64_t stamp, uint64_t now)
{
	if (!env.layout.is_node(to))
		return;
	Peer &p = nodes_[(size_t)to];
	p.stamp = stamp;
	p.at = now;
	p.heard = p.open = false;
}

}	// namespace protocol
