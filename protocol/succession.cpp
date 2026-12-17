#include "protocol/succession.h"

#include <algorithm>

#include "protocol/msg.h"
#include "protocol/order.h"

namespace protocol {

bool succession_before(uint32_t req, int a, int b)
{
	const uint64_t ka = order_start(a, req), kb = order_start(b, req);
	return ka != kb ? ka < kb : a < b;
}

std::vector<int32_t> succession_places(uint32_t req, const std::vector<char> &spare)
{
	std::vector<int> order;
	for (int n = 0; n < (int)spare.size(); n++)
		if (spare[n])
			order.push_back(n);
	std::sort(order.begin(), order.end(), [req](int a, int b) { return succession_before(req, a, b); });
	std::vector<int32_t> out(spare.size(), -1);
	for (size_t i = 0; i < order.size(); i++)
		out[order[i]] = (int32_t)i;
	return out;
}

int32_t layout_place(const Layout &lay, uint32_t req, int n)
{
	int32_t place = 0;
	for (int x = lay.S; x < lay.N; x++)
		if (x != n && succession_before(req, x, n))
			place++;
	return place;
}

int layout_first_client(const Layout &lay, uint32_t req)
{
	int first = -1;
	for (int x = lay.S; x < lay.N; x++)
		if (first < 0 || succession_before(req, x, first))
			first = x;
	return first;
}

uint64_t poll_round_ns(const Layout &lay, const Link &link, const Settings &set)
{
	// a poll's data with one token in it (PollData): place, the tokens' first and count, one token, no nodes asked of,
	// no holders
	constexpr uint64_t POLL_DATA = 6 * 4;
	const uint64_t sends = (uint64_t)lay.N * ((uint64_t)(link.core_out_us * 1000) + link.ns(POLL_DATA));
	return ms_ns(set.tick_ms) + 2 * sends + (uint64_t)(link.delay_ms * 1e6);
}

}	// namespace protocol
