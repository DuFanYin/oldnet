// Tests of a request's requester (protocol/requester/requester.h), and a request lost on its way.
#include <algorithm>
#include <set>

#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// The requester: the request to every node; a token its client hands on taken, the client remembered; none for a poll
// period: the tokens it lacks pulled of the client and three nodes; a node's answers; another token where it had one
// said WRONG
void test_requester()
{
	const Layout lay = ring_layout(2, 2, 8, 2, 0);
	const Settings set = settings_for_tests();
	Cap net;
	const int me = 2 * lay.N;
	Requester q(lay, set, net, me, 1, std::vector<int32_t>(20, 5), 3);
	q.start(1 * S);
	CHECK(net.of(K_REQUEST).size() == (size_t)lay.N);
	Request r;
	CHECK(unpack_request(net.of(K_REQUEST)[0]->second.data, r) && r.requester == me && r.n_gen == 3 && r.prompt.size() == 20 &&
	      r.tokens.empty());
	auto token = [&](int src, int k, int32_t tok) {
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 0);
		name_value(m.h, ValueName{ V_TOKEN, 0, 0, q.M - 1 + k });
		m.h.src = src;
		m.data.resize(4);
		memcpy(m.data.data(), &tok, 4);
		return m;
	};
	q.message(2 * S, token(lay.client_of(5), 0, 70));
	CHECK(q.tokens().out() == std::vector<int32_t>{ 70 } && q.client() == lay.client_of(5));
	CHECK(net.logged("requester 16: request 1 token 0 (from client 5)"));
	net.out.clear();
	q.tick(2 * S + S / 2);
	CHECK(net.of(K_PULL).empty());
	q.tick(3 * S + 1);
	const auto pulls = net.of(K_PULL);
	CHECK(pulls.size() == 4 && pulls[0]->first == lay.client_of(5));
	std::vector<ValueName> names;
	CHECK(pulled_names(pulls[0]->second, names) && names.size() == 2 && names[0].step == q.M && names[1].step == q.M + 1);
	q.message(3 * S + 2, token(2, 1, 71));
	q.message(3 * S + 3, token(3, 2, 72));
	CHECK(q.done() && q.tokens().out() == (std::vector<int32_t>{ 70, 71, 72 }) && net.logged("has every token"));
	q.message(3 * S + 4, token(1, 0, 99));
	CHECK(net.logged("WRONG"));
}

// A request lost on its way to every node: a node asked by its requester for the tokens of a request it does not know
// pulls the request of the requester (not taken for the request's start: no client is judged gone until gone_ms), and
// any node that knows of a request and lacks it pulls it every poll period, whatever its stage, of the clients it hears,
// else of its shard's nodes; the requester gives it to a node that pulls it
void test_request_lost()
{
	RoleScene s(5), t(7);				// node 5 on shard 1, of stage 0; node 7 on shard 3, of stage 1
	for (RoleScene *x : { &s, &t }) {
		x->mate_heard(2 * S);
		Msg pull = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		pull.h.attempt = make_attempt(1, -1);
		pull.h.src = x->requester;
		pull.data = ask_data({ ValueName{ V_TOKEN, 0, 0, 3 } });
		x->io.out.clear();
		x->n->message(3 * S, std::move(pull));
		bool asked = false;
		for (const auto &[to, m] : x->io.out) {
			std::vector<ValueName> names;
			asked = asked || (to == x->requester && m.h.type == K_PULL && pulled_names(m, names) && names.size() == 1 &&
					  names[0].kind == V_REQ);
		}
		CHECK(asked);
		x->io.out.clear();
		for (uint64_t k = 1; k <= 20; k++)
			x->n->tick(3 * S + k * 100 * MS);
		bool pulled = false;		// of the node of its shard it heard (the mate): it hears no client
		for (const auto &[to, m] : x->io.out) {
			std::vector<ValueName> names;
			pulled = pulled || (to == x->lay.home(x->x) && m.h.type == K_PULL && pulled_names(m, names) &&
					    std::any_of(names.begin(), names.end(), [](const ValueName &n) { return n.kind == V_REQ; }));
		}
		CHECK(pulled);
		CHECK(x->io.begun.empty());			// not the request's start: no client taken for gone yet
	}
	const Layout lay = ring_layout(2, 2, 8, 2, 0);
	const Settings set = settings_for_tests();
	Cap net;
	Requester q(lay, set, net, 2 * lay.N, 1, std::vector<int32_t>(20, 5), 3);
	q.start(1 * S);
	net.out.clear();
	Msg pull = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	pull.h.src = 6;
	pull.data = ask_data({ ValueName{ V_REQ, 0, 0, 0 } });
	q.message(2 * S, std::move(pull));
	Request r;
	CHECK(net.of(K_REQUEST).size() == 1 && net.of(K_REQUEST)[0]->first == 6 &&
	      unpack_request(net.of(K_REQUEST)[0]->second.data, r) && r.prompt.size() == 20);
}
