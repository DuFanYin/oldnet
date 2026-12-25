#include "protocol/serving/weights_exchange.h"

#include <algorithm>

namespace protocol {

// The ranges of shards' weights and of stages' tables asked of it: read of its storage, ranges_read_most held at once,
// read or being read; and besides, one asked only as one more copy (Job::spare), read when no other waits to be. So
// what is read for one more copy, and held while its pieces wait behind all else on the link up, keeps no range from
// being read for those on its shard.
// While another waits to be read, one held goes once no one has asked for it for a few times what an answer takes (who
// took it whole asks no more; who asks on has it read again)
void WeightsExchange::make(uint64_t now)
{
	const auto waits = [](const auto &kv) { return !kv.second.making; };
	if (std::any_of(out.jobs.begin(), out.jobs.end(), waits))
		read.drop([&](const Name &, const Values::Held &h) { return now - h.used > times.quiet_after(terms.link); });
	const auto being_read = [&](const Name &n) {
		const auto it = out.jobs.find(n);
		return it != out.jobs.end() && it->second.making;
	};
	if (spare_read && !read.held(*spare_read) && !being_read(*spare_read))
		spare_read.reset();
	size_t reading = read.that_go().size() + (size_t)std::count_if(out.jobs.begin(), out.jobs.end(), [](const auto &kv) { return kv.second.making; }) -
			 (spare_read ? 1 : 0);
	bool others_wait = false;
	for (const bool spares : { false, true })
		for (auto it = out.jobs.begin(); it != out.jobs.end();) {
			const Name &n = it->first;
			Job &s = it->second;
			bool keep = true;
			if (!s.making && s.spare == spares) {
				const uint64_t range = terms.range_bytes, off = (uint64_t)n.step * range, total = graph.stored_bytes(n);
				keep = res.holds(n) && off < total;
				if (keep && (spares ? !spare_read && !others_wait : reading < ranges_read_most)) {
					store.range_read(n, off, (size_t)std::min(range, total - off));
					s.making = true;
					if (spares)
						spare_read = n;
					else
						reading++;
				} else
					others_wait |= keep;
			}
			it = keep ? std::next(it) : out.jobs.erase(it);
		}
}

const std::vector<Want> &WeightsExchange::wants(const Sources &src, const std::vector<Peers::Changed> &, const std::vector<int32_t> &, bool &same)
{
	ranges.clear();
	if (res.pulled) {
		int storing = 0;
		const Name &any = res.pulled->unit;
		for (int32_t x : src.candidates(Want{ any }, reading()))
			if (const Entry *e = src.peers.ev.answering_entry(x, src.now); e && src.makes(x, *e, any, reading()))
				storing++;
		for (const Name &n : res.lacked(std::clamp(storing, 2, terms.link.givers_at_once())))
			ranges.push_back(Want{ n });
	}
	same = listed(in, ranges);
	return ranges;
}

}	// namespace protocol
