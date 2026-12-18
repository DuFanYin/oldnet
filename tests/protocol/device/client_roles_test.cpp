// Tests of the clients a device holds (protocol/device/client_roles.h).
#include <algorithm>
#include <set>

#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// A device's clients (ClientRoles): what comes to its client endpoint goes to the client of its request alone, and of a
// request it holds no client of, nowhere; one the node asks to end goes (yields), logged, the node not told back
void test_client_roles()
{
	const Layout lay = ring_layout(2, 2, 8, 2, 0);
	const Settings set = settings_for_tests();
	Cap net;
	std::vector<uint32_t> ended;
	ClientRoles roles(lay, set, 3, net, [&](uint64_t, uint32_t r) { ended.push_back(r); });
	roles.client_begins(1 * S, client_start(set, 1, std::vector<int32_t>(20, 5), 4));
	roles.client_begins(1 * S, client_start(set, 2, std::vector<int32_t>(20, 5), 4));
	CHECK(roles.clients().size() == 2 && roles.clients().at(1)->id == lay.client_of(3) && roles.clients().at(2)->id == lay.client_of(3));
	CHECK(net.logged("client 11: request 2: begins on node 3 with 0 tokens, attempt 1"));
	const int M = roles.clients().at(1)->M;
	auto token = [&](uint32_t r, int k, int32_t tok) {
		Msg m = make_msg((uint16_t)K_VALUE, r, 0, 0, 0);
		name_value(m.h, ValueName{ V_TOKEN, 0, 0, M - 1 + k });
		m.h.src = 0;
		m.data.resize(4);
		memcpy(m.data.data(), &tok, 4);
		return m;
	};
	roles.message(2 * S, token(2, 0, 70));
	roles.message(2 * S, token(3, 0, 71));
	CHECK(roles.clients().at(2)->tokens().out() == std::vector<int32_t>{ 70 } && roles.clients().at(1)->tokens().out().empty());
	roles.client_ends(3 * S, 1);
	CHECK(roles.clients().size() == 1 && roles.clients().count(2) && ended.empty());
	CHECK(net.logged("client 11: request 1: ends on node 3 (yields): attempt 1, 0 recomputations, 0 assigns"));
}
