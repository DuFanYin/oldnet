// Tests of the order of succession of a request's coordinator (protocol/succession.h).
#include <algorithm>
#include <set>

#include "tests/protocol/harness.h"

using namespace protocol;

// The order of succession is a total order for each request; the places the coordinator tells are each spare node's among
// the spare ones; as the layout gives them, those of the nodes from S on, the first of them layout_first_coordinator. A
// poll round: a tick, the N polls' sends twice, a link's delay.
TEST(succession_order)
{
	const Layout layout = ring_layout(2, 2, 10, 2, 0);		// S = 4: nodes 4 - 9 can be spared by the layout
	for (uint32_t r : { 1u, 2u, 7u }) {
		for (int a = 0; a < layout.N; a++)
			for (int b = 0; b < layout.N; b++)
				if (a != b)
					CHECK(succession_before(r, a, b) != succession_before(r, b, a));
		std::vector<char> spare(layout.N, 0);
		for (int n = layout.S; n < layout.N; n++)
			spare[n] = 1;
		const std::vector<int32_t> places = succession_places(r, spare);
		std::set<int32_t> seen;
		for (int n = 0; n < layout.N; n++) {
			CHECK(places[n] == (n >= layout.S ? layout_place(layout, r, n) : -1));
			if (n >= layout.S)
				seen.insert(places[n]);
		}
		CHECK(seen.size() == (size_t)(layout.N - layout.S) && *seen.begin() == 0 && *seen.rbegin() == layout.N - layout.S - 1);
		const int first = layout_first_coordinator(layout, r);
		CHECK(first >= layout.S && places[first] == 0);
	}
	CHECK(layout_first_coordinator(ring_layout(2, 2, 4, 2, 0), 1) == -1);	// N = S: none can be spared
	const Settings set = settings_for_tests();
	const uint64_t sends = (uint64_t)layout.N * (default_link.core.out + default_link.ns(24));
	CHECK(poll_round_ns(layout, default_link, set) == ms_ns(set.tick_ms) + 2 * sends + (uint64_t)(default_link.delay_ms * 1e6));
}
