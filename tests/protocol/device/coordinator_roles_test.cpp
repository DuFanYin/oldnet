// Tests of the coordinators a device holds (protocol/device/coordinator_roles.h).
#include <algorithm>
#include <set>

#include "tests/protocol/harness.h"

using namespace protocol;

// A device's coordinators (CoordinatorRoles): what comes to its coordinator endpoint goes to the coordinator of its request alone, and of a
// request it holds no coordinator of, nowhere; one the node asks to end goes (steps down), logged, the node not told back
TEST(coordinator_roles)
{
	const Layout layout = ring_layout(2, 2, 8, 2);
	const Settings set = settings_for_tests();
	Cap net;
	std::vector<uint32_t> ended;
	Uplink up(default_link);
	CoordinatorRoles roles(layout, set, 3, net, up, [&](uint64_t, uint32_t r) { ended.push_back(r); });
	roles.coordinator_begins(1 * S, coordinator_start(set, 1, std::vector<int32_t>(20, 5), 4));
	roles.coordinator_begins(1 * S, coordinator_start(set, 2, std::vector<int32_t>(20, 5), 4));
	CHECK(roles.coordinators().size() == 2 && roles.coordinators().at(1)->id == layout.coordinator_of(3) && roles.coordinators().at(2)->id == layout.coordinator_of(3));
	CHECK(net.logged("coordinator 11: request 2: begins on node 3 with 0 tokens, attempt 1"));
	const int M = roles.coordinators().at(1)->M;
	auto token = [&](uint32_t r, int k, int32_t tok) {
		Msg m = make_msg(MsgKind::value, r, 0, 0, 0);
		name_value(m.h, ValueName{ v_token, 0, 0, M - 1 + k });
		m.h.src = 0;
		m.data.resize(4);
		memcpy(m.data.data(), &tok, 4);
		return m;
	};
	roles.message(2 * S, token(2, 0, 70));
	roles.message(2 * S, token(3, 0, 71));
	CHECK(roles.coordinators().at(2)->tokens().out() == std::vector<int32_t>{ 70 } && roles.coordinators().at(1)->tokens().out().empty());
	roles.coordinator_ends(3 * S, 1);
	CHECK(roles.coordinators().size() == 1 && roles.coordinators().count(2) && ended.empty());
	CHECK(net.logged("coordinator 11: request 1: ends on node 3 (steps down): attempt 1, 0 recomputations, 0 assigns"));
}
