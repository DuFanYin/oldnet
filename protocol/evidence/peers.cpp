#include "protocol/evidence/peers.h"

#include <iterator>
#include <numeric>


namespace protocol {

uint32_t Peers::stride_of(int32_t id, int32_t nodes)
{
	if (nodes < 3)
		return 1;
	const uint32_t others = (uint32_t)nodes - 1;
	uint32_t s = 1 + (uint32_t)(((uint64_t)(uint32_t)id * 0x9e3779b97f4a7c15ull) >> 32) % others;
	while (std::gcd(s, others) != 1)
		s = s % others + 1;
	return s;
}

int32_t Peers::meet(uint64_t now, bool period)
{
	if (env.layout.N < 2)
		return -1;
	if (!period) {
		// no node is being met (or it answered), or its answer may still come
		if (met < 0 || now - met_at < again)
			return -1;
	}
	met = (int32_t)(((uint64_t)env.id + 1 + (uint64_t)meet_turn++ * stride % ((uint64_t)env.layout.N - 1)) % (uint64_t)env.layout.N);
	met_at = now;
	return met;
}

void Peers::hear(const Datagram &d, uint64_t now, bool &back)
{
	const bool node = env.layout.is_node(d.from);
	// a requester beyond the requesters_heard whose word it keeps is not heard until another is forgotten
	const Evidence &heard = ev;
	const auto first = heard.seen.lower_bound(env.layout.N);
	if (!(node || heard.seen.count(d.from) || std::distance(first, heard.seen.end()) < requesters_heard))
		return;
	// the network was not cut until then
	const std::optional<uint64_t> cut_off = node ? ev.refutes_absence(d, now) : std::nullopt;
	const Change c = ev.heard(d, now);
	hearsay.heard(d, now);
	back = roster.heard(d, ev.life, now);
	if (node && (c.self || c.lane || c.answers || c.life))
		changed.push_back(d.from);
	// A node judged absent answers, in the same life: the network was cut, and those judged absent meanwhile may be
	// present too. (One whose timeout had run out while that node still answered was not judged by the cut, and
	// stays absent.) Each is as if never asked.
	if (cut_off)
		for (int32_t x : ev.forget_absences(now, *cut_off))
			changed.push_back(x);
}

// A requester is forgotten two timeouts after its last word at the earliest: not heard for one, it is judged from then
// on, and forgotten if it has not spoken for one more (Evidence::judge_from). Whether it is there decides nothing. A
// forgotten one is appended to `changed` here, because Evidence::turned says nothing of an endpoint whose entry is erased.
void Peers::period(uint64_t now)
{
	ev.forget_absent_requesters(now, [&](int32_t x) {
		changed.push_back(x);
	});
}

}	// namespace protocol
