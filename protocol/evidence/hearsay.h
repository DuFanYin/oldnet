// Hearsay (spec: Hearsay): when each node was last known alive, by its own word or by another's, and from that which
// nodes are gone. Only a word that echoes this endpoint's stamp counts, so a node is never taken to be alive later than
// it was, however long the word was on its way.
#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/layout.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace protocol {

class Hearsay {
public:
	// nominal: the link's condition by its profile; nodes: how many (an endpoint from there on is a requester)
	Hearsay(const Timing &times, const Link &nominal, int32_t nodes)
		: timeout(times.timeout), silence(times.poll + times.quiet_after(nominal)), nodes(nodes), alive_((size_t)nodes), taken_gone_((size_t)nodes)
	{
		for (int32_t x = 0; x < nodes; x++)	// none is gone before a timeout
			stays_.insert({ timeout, x });
	}
	const uint64_t timeout;
	// With no echoed word for this long, it is this endpoint that hears no one. The endpoint that speaks least
	// often, a requester, speaks once a poll period, and its word comes at most as late as an answer may. The
	// oldest known-alive time with nothing amiss, plus this, is within the timeout: no node is gone before the
	// silence is seen.
	const uint64_t silence;
	const int32_t nodes;
	// Since when this endpoint hears others: its first echoed word, or the first after a silence (0: never). Who
	// hears no one judges no one: cut off, every other node would grow old at once. So a timeout runs from here at
	// the earliest.
	uint64_t hears_since = 0;

	// Memory budget (Node::held_most), bytes per node: alive_, taken_gone_, and its node in stays_ or went_.
	static constexpr uint64_t alive_held = 8 + 1 + 48;
	static uint64_t held_most(const Layout &layout) { return (uint64_t)layout.N * alive_held; }

	// A datagram heard at `now`, its echo already this endpoint's own or none (Evidence::own_echo). With an echo at
	// time s of this endpoint's clock: its sender, a node, was alive at s; a node it says was last alive `ago`
	// before (Datagram::ago, rounded up by the sender) was alive at s - ago. With no echo it says nothing of when.
	void heard(const Datagram &d, uint64_t now)
	{
		if (d.echo.t == 0)
			return;
		if (!hears(now))
			hears_since = now;
		heard_at_ = now;
		if (d.from >= nodes)
			return;
		known_alive(d.from, d.echo.t);
		for (size_t k = 0; k < d.ago.size(); k++)
			if (const uint64_t before = d.ago[k] * ago_unit; d.ago[k] != ago_unknown && before < d.echo.t)
				known_alive(d.ago_from + (int32_t)k, d.echo.t - before);
	}

	// Node x was alive at this time of this endpoint's clock, or later (0: unknown).
	uint64_t alive_at(int32_t x) const { return alive_[(size_t)x]; }
	// An echoed word came, from any endpoint, less than a silence ago.
	bool hears(uint64_t now) const { return heard_at_ != 0 && now - std::min(now, heard_at_) < silence; }
	// Not known alive for a timeout, all of it while this endpoint hears others. None is gone while it hears no
	// one.
	bool gone(int32_t x, uint64_t now) const { return hears(now) && now - std::min(now, std::max(alive_at(x), hears_since)) >= timeout; }

	// gone(x) changes with time alone. went() returns the nodes for which it changed since the last call, so that
	// what is cached of it (Placement::gone) is updated for those and no other; taken_gone(x) is its value as of
	// that call. While this endpoint hears no one, nothing changes; when it hears again, every node counts as
	// present until a timeout from then.
	bool taken_gone(int32_t x) const { return taken_gone_[(size_t)x] != 0; }
	std::vector<int32_t> went(uint64_t now)
	{
		std::vector<int32_t> out;
		if (!hears(now))
			return out;
		const auto stays = [&](int32_t x) {
			taken_gone_[(size_t)x] = 0;
			stays_.insert({ std::max(alive_at(x), hears_since) + timeout, x });
			out.push_back(x);
		};
		if (judged_since_ != hears_since) {	// it hears again
			judged_since_ = hears_since;
			for (int32_t x : std::exchange(went_, {}))
				stays(x);
		}
		for (int32_t x : std::exchange(back_, {}))
			if (taken_gone_[(size_t)x] && !gone(x, now)) {
				went_.erase(x);
				stays(x);
			}
		while (!stays_.empty() && stays_.begin()->first <= now) {
			const int32_t x = stays_.begin()->second;
			stays_.erase(stays_.begin());
			if (const uint64_t at = std::max(alive_at(x), hears_since) + timeout; at > now)
				// known alive since it was queued: requeued at its new deadline
				stays_.insert({ at, x });
			else {
				taken_gone_[(size_t)x] = 1;
				went_.insert(x);
				out.push_back(x);
			}
		}
		return out;
	}

	// The column a datagram carries (Datagram::ago): for the nodes from `from` on, as many as fit, how long ago
	// each was last known alive, in ago_unit rounded up; ago_unknown if unknown or longer than a byte says. own:
	// this node, alive now.
	std::vector<uint8_t> ago(int32_t from, int32_t own, uint64_t now) const
	{
		std::vector<uint8_t> out;
		for (int32_t x = from; x < nodes && out.size() < ago_most; x++) {
			const uint64_t at = x == own ? now : alive_at(x), units = at ? (now - std::min(now, at) + ago_unit - 1) / ago_unit : ago_unknown;
			out.push_back((uint8_t)std::min<uint64_t>(units, ago_unknown));
		}
		return out;
	}

private:
	std::vector<uint64_t> alive_;	// by node (alive_at)
	uint64_t heard_at_ = 0;		// when the last echoed word came (0: none yet)
	void known_alive(int32_t x, uint64_t at)
	{
		if (x >= nodes || at <= alive_[(size_t)x])
			return;
		alive_[(size_t)x] = at;
		if (taken_gone_[(size_t)x])
			back_.push_back(x);
	}
	// State of the last went() call: by node, whether it was gone; the nodes not gone, by the deadline each is next
	// checked at; the nodes gone; of those, the ones known alive since, to be checked; and hears_since as of that
	// call.
	std::vector<uint8_t> taken_gone_;
	std::set<std::pair<uint64_t, int32_t>> stays_;
	std::set<int32_t> went_;
	std::vector<int32_t> back_;
	uint64_t judged_since_ = 0;
};

}	// namespace protocol
