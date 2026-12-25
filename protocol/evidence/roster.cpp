#include "protocol/evidence/roster.h"

#include <algorithm>
#include <utility>

namespace protocol {

void Roster::own(const Life &life, int32_t shard, const OffLayout &storage, std::vector<int32_t> holds)
{
	std::sort(holds.begin(), holds.end());
	holds.erase(std::unique(holds.begin(), holds.end()), holds.end());
	std::erase_if(holds, [&](int32_t q) { return q == shard || q == layout.home(id); });
	if (holds.size() > listings_most)	// (what a datagram's byte counts: of the values it holds a node may say less)
		holds.resize(listings_most);
	Listing e{ id, life, own_.seq, shard, storage, std::move(holds) };
	const bool first = own_.node != id;
	if (!first && (e.shard != own_.shard || e.storage != own_.storage || e.left != own_.left))
		e.seq++;
	if (!first && e == own_)
		return;
	own_ = std::move(e);
	kept_ = kept_ || !as_layout(own_);
	if (kept_)
		put(own_);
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
	// (its own: what it holds, as any node; where it is its tables do not say, for it asks nothing of itself, and its
	// place among those that ask is the one its home gives it)
	graph.said(e.node, e.node == id ? layout.home(id) : e.shard, e.left, e.storage.besides());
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
	if (layout.is_node(d.from)) {
		if (Peer &was = nodes_[(size_t)d.from]; !was.met) {
			was.life = d.stamp.life;
			was.met = true;
		} else if (d.stamp.life != was.life) {
			if (d.stamp.life < was.life)
				return false;	// of a process before: it says nothing of the roster its node has now
			was = Peer{ d.stamp.life };	// another process: its roster began empty
			was.met = true;
		}
	}
	Peer &p = peer(d.from);
	if (p.down == 0) {	// (nothing told yet: from the latest)
		p.top = changes_;
		p.down = changes_ + 1;
	}
	// The entries it tells, each taken if it is later than the one kept of its node. It has them: told every change up to
	// here, it is told every change still
	const bool level = p.top == changes_;
	bool own = false;
	uint32_t above = 0;
	for (const Listing &e : d.entries) {
		if (!layout.is_node(e.node))
			continue;
		if (e.node == id) {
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
	// ... of this node itself, which another keeps. Its own entry is made of what the node is and of nothing else:
	// none is taken of another. It keeps its own from here, so that the other, if earlier, goes; one of its life that
	// is other than its own and not earlier, it says its own above; one of another life its node is told of, which
	// takes a later life if that one is not earlier (other_life)
	if (own && own_.node == id && (!kept_ || above > own_.seq)) {
		own_.seq = std::max(own_.seq, above);
		kept_ = true;
		put(own_);
	}
	if (p.stamp != 0 && d.echo.life == mine && d.echo.t >= p.stamp)
		p.heard = true;
	if (d.roster == digest_) {
		p.same = p.top = changes_;
		p.down = changes_ + 1;
		p.stamp = p.since = 0;
		p.due = false;
		return false;
	}
	const bool unheard = p.stamp != 0 && !p.heard;	// what it was told last it has not echoed
	if (unheard ? now - p.at >= again : more(p))
		return p.due = true;
	if (!d.entries.empty()) {	// it told, and they differ still: answered, it goes on
		p.since = 0;
		return p.due = true;
	}
	if (unheard)
		return false;
	// Nothing to tell it, and it told nothing: it has what this one lacks, and is told that they differ, once in the
	// time an answer takes. They stay so only if one took the other to have what it has not (a requester that started
	// again says so by no life): once that has lasted a poll period, all is told again
	if (p.since == 0)
		p.since = now;
	else if (now - p.since >= poll) {
		const Peer was = p;
		p = Peer{ was.life };
		p.met = was.met;
		p.top = changes_;
		p.down = changes_ + 1;
		return p.due = true;
	}
	if (p.said != 0 && now - p.said < again)
		return false;
	p.said = now;
	return p.due = true;
}

std::vector<Listing> Roster::tell(int32_t to, size_t room, uint64_t now, bool there)
{
	if (!layout.is_node(to) && !others_.count(to))
		return {};	// a requester not heard (its roster is not known to differ: nothing is kept of it)
	Peer &p = peer(to);
	const bool due = std::exchange(p.due, false);
	if (p.same == changes_ || !(due || there))
		return {};
	if (p.down == 0) {
		p.top = changes_;
		p.down = changes_ + 1;
	}
	if (p.open) {	// what was given last has not gone: as if not given
		p.top = p.was_top;
		p.down = p.was_down;
	} else if (p.stamp != 0 && !p.heard) {
		if (now - p.at < again)
			return {};	// what it was told last is on its way
		p.top = p.was_top;	// ... is lost: again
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
	// those changed since it was last told, the earliest first; then those before, the latest first, down to what it
	// had when the two were the same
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
	Peer &p = peer(to);
	p.stamp = stamp;
	p.at = now;
	p.heard = p.open = false;
	p.since = 0;
}

}	// namespace protocol
