// Tests of the order of succession of a request's client (protocol/succession.h).
#include <algorithm>
#include <set>

#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// The order of succession is a total order for each request; the places the client tells are each spare node's among
// the spare ones; as the layout gives them, those of the nodes from S on, the first of them layout_first_client. A
// poll round: a tick, the N polls' sends twice, a link's delay.
void test_succession_order()
{
	const Layout lay = ring_layout(2, 2, 10, 2, 0);		// S = 4: nodes 4 - 9 can be spared by the layout
	for (uint32_t r : { 1u, 2u, 7u }) {
		for (int a = 0; a < lay.N; a++)
			for (int b = 0; b < lay.N; b++)
				if (a != b)
					CHECK(succession_before(r, a, b) != succession_before(r, b, a));
		std::vector<char> spare(lay.N, 0);
		for (int n = lay.S; n < lay.N; n++)
			spare[n] = 1;
		const std::vector<int32_t> places = succession_places(r, spare);
		std::set<int32_t> seen;
		for (int n = 0; n < lay.N; n++) {
			CHECK(places[n] == (n >= lay.S ? layout_place(lay, r, n) : -1));
			if (n >= lay.S)
				seen.insert(places[n]);
		}
		CHECK(seen.size() == (size_t)(lay.N - lay.S) && *seen.begin() == 0 && *seen.rbegin() == lay.N - lay.S - 1);
		const int first = layout_first_client(lay, r);
		CHECK(first >= lay.S && places[first] == 0);
	}
	CHECK(layout_first_client(ring_layout(2, 2, 4, 2, 0), 1) == -1);	// N = S: none can be spared
	const Settings set = settings_for_tests();
	const uint64_t sends = (uint64_t)lay.N * ((uint64_t)(default_link.core_out_us * 1000) + default_link.ns(24));
	CHECK(poll_round_ns(lay, default_link, set) == ms_ns(set.tick_ms) + 2 * sends + (uint64_t)(default_link.delay_ms * 1e6));
}
