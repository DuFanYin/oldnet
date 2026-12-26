#include "protocol/serving/weights_exchange.h"

#include <algorithm>

namespace protocol {

// The ranges of shards' weights and of stages' tables asked of it, read of its storage a few at once (Reads): what is only
// one more copy for who asks has a room of its own, and is read when no other waits to be, so that it keeps no range
// from being read for those on its shard while its pieces wait behind all else on the link up
void WeightsExchange::read(uint64_t now)
{
	reads.next(now, times, terms.link, [&](const Name &n, Class) {
		const uint64_t range = terms.range_bytes, off = (uint64_t)n.step * range, total = graph.stored_bytes(n);
		if (!res.holds(n) || off >= total)
			return false;
		store.range_read(n, off, (size_t)std::min(range, total - off));
		return true;
	});
}

void WeightsExchange::say_wants(const Sources &src, const std::vector<int32_t> &)
{
	std::vector<Want> ranges;
	if (res.pulled) {
		int storing = 0;
		const Name &any = res.pulled->unit;
		for (int32_t x : src.candidates(Want{ any }, reading()))
			if (const Entry *e = src.peers.ev.answering_entry(x, src.now))
				storing += src.maker(x, *e, any, reading()) != Maker::no;
		const bool copy = one_more_copy();
		const int givers = std::clamp(storing, 1, terms.link.givers_at_once());
		for (const Name &n : res.lacked(givers * Residence::of_each))
			if (!copy || !pressed || in.asked.count(n)) {
				ranges.push_back(Want{ n });
				ranges.back().of = copy ? Class::spare : Class::bulk;
			}
		res.pulled->places = copy ? 0 : std::min(givers, res.pulled->to_come());
	}
	in.say(ranges);
}

}	// namespace protocol
