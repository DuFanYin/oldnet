// The protocol's tests (protocol/test_main.cpp): the client's role (protocol/succession.h): the order and places, when a node takes the
// role over, a node taking it over and yielding it, the end of a request told on, a device's clients (ClientRoles), the
// requester, and a request lost on its way.
#include <algorithm>
#include <set>

#include "protocol/test_harness.h"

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

// When a node takes the role over (RequestClients::takes_over_at): at the request's start (from its requester) the first
// in the order at once, the others as for a client gone; else gone_ms after it last heard of a client, and its place
// times a round. One cut off from the client but hearing of it through others is never due while the client polls.
void test_takes_over_at()
{
	const uint64_t gone = 4 * S, round = 40 * MS;
	RequestClients first(10 * S, 0, true), second(10 * S, 1, true);
	CHECK(first.takes_over_at(gone, round) == 10 * S);
	CHECK(second.takes_over_at(gone, round) == 10 * S + gone + round);
	first.heard_from(20, 11 * S);		// a client: no more at the start
	first.heard_of(11 * S);
	CHECK(first.takes_over_at(gone, round) == 11 * S + gone);
	first.placed(3);			// told its place
	CHECK(first.takes_over_at(gone, round) == 11 * S + gone + 3 * round);
	first.placed(-1);			// one that cannot be spared: its place as it was
	CHECK(first.place() == 3);
	RequestClients learnt(10 * S, 0, false);	// learnt of from a node: not at its start, first or not
	CHECK(learnt.takes_over_at(gone, round) == 10 * S + gone);
	for (uint64_t t = 11; t < 30; t++) {	// the client heard of through others, its age up to two seconds
		learnt.heard_of((t - 2) * S);
		CHECK(learnt.takes_over_at(gone, round) > t * S);
	}
}

namespace {

// node x of a layout, loaded at 1 s, request 1 from its requester; its shard's other node (home(x): nodes 0 - 3 are on
// shards 0 - 3) heard when the test says, its record saying the request's empty state usable: as far on as node x,
// and before it (lower-numbered), it stays by the guard's rule, and node x can be spared
struct RoleScene {
	Layout lay = ring_layout(2, 2, 10, 2, 0);		// S = 4: nodes 4 - 9 can be spared by the layout
	Settings set = settings_for_tests();
	FakeIo io;
	std::unique_ptr<Node> n;
	Request r;
	const int requester = 2 * lay.N;
	NodeRecord mate;
	int x;

	explicit RoleScene(int node) : x(node)
	{
		n = std::make_unique<Node>(lay, default_link, set, x, io, io);
		n->start(1 * S, 1, lay.stores[x]);
		n->loaded(1 * S + 1, n->membership().load_epoch(), true);
		mate.shard = lay.home(x);
		mate.ready = true;
		mate.version = 1ull << 32;
		r.requester = requester;
		r.n_gen = 4;
		r.prompt.assign(20, 5);
		mate.requests = { RequestStatus{ 1, make_attempt(1, -1), -1, true } };
	}
	void mate_heard(uint64_t t)
	{
		mate.counter++;
		n->message(t, record_msg(mate, lay.home(x)));
	}
	void request(uint64_t t) { n->message(t, request_msg(r, make_attempt(1, -1), requester)); }
	// node `on`'s client's first poll of node x (its client endpoint's)
	Msg poll_of_client_on(int on, uint64_t t)
	{
		Cap cap;
		Client c(lay, set, cap, lay.client_of(on), client_start(set, 1, r.prompt, r.n_gen, {}, requester));
		c.start(t);
		c.tick(t);
		for (auto &[to, m] : cap.out)
			if (to == x && m.h.type == K_POLL)
				return m;
		return Msg{};
	}
};

}	// namespace

// The first of the layout's order takes the role at the request's start, once it can be spared (another node of its
// shard heard): it leaves its shard and keeps its weights (nothing loaded again), and its device is asked to hold the
// request's client, from the request it has
void test_takes_client_role()
{
	RoleScene s(layout_first_client(ring_layout(2, 2, 10, 2, 0), 1));
	s.request(3 * S);
	s.n->tick(3 * S + 1);
	CHECK(s.io.begun.empty());			// alone on its shard as it knows it: it cannot be spared
	// (at a request's start the node takes it once the other's record says the request: within a poll period)
	s.mate_heard(3 * S + 2);
	s.n->tick(3 * S + 3);
	CHECK(s.io.begun.size() == 1 && s.io.begun[0].req_id == 1 && s.io.begun[0].request.prompt == s.r.prompt &&
	      s.io.begun[0].request.requester == s.requester && s.io.begun[0].attempt == make_attempt(1, -1));
	const Membership &m = s.n->membership();
	CHECK(m.holds_client(1) && m.shard() == -1 && !m.ready() && m.weights() == s.lay.home(s.x) && s.io.loads == 1);
	CHECK(s.io.logged("takes the client's role over") && s.io.logged("leaves shard"));
	// its record says so: on no shard
	CHECK(s.n->own_record().record(false).shard == -1 && !s.n->own_record().record(false).ready);
}

// The second of the layout's order waits gone_ms and a round at the request's start; a poll from a client after it in
// the order changes nothing; one before it: it yields, back on its shard, ready at once (its weights loaded), and asks
// its neighbours for their records (REC_READY)
void test_yields_client_role()
{
	const Layout lay = ring_layout(2, 2, 10, 2, 0);
	int second = -1;
	for (int x = lay.S; x < lay.N; x++)
		if (layout_place(lay, 1, x) == 1)
			second = x;
	RoleScene s(second);
	s.mate_heard(2 * S);
	s.request(3 * S);
	s.n->tick(3 * S + 1);
	CHECK(s.io.begun.empty());
	const uint64_t due = 3 * S + ms_ns(s.set.gone_ms) + poll_round_ns(s.lay, default_link, s.set);
	s.mate_heard(due - S);
	s.n->tick(due - 1);
	CHECK(s.io.begun.empty());
	s.n->tick(due);
	CHECK(s.io.begun.size() == 1 && s.n->membership().holds_client(1));
	int after = -1;
	for (int x = 0; x < s.lay.N; x++)
		if (x != second && succession_before(1, second, x))
			after = x;
	if (after >= 0) {
		s.n->message(due + S, s.poll_of_client_on(after, due + S));
		CHECK(s.io.ended.empty() && s.n->membership().holds_client(1));
	}
	const size_t out_before = s.io.out.size();
	s.n->message(due + 2 * S, s.poll_of_client_on(layout_first_client(s.lay, 1), due + 2 * S));
	CHECK(s.io.ended == std::vector<uint32_t>{ 1 } && !s.n->membership().holds_clients());
	CHECK(s.n->membership().shard() == s.lay.home(second) && s.n->membership().ready() && s.io.loads == 1);
	CHECK(s.io.logged("this one yields") && s.io.logged(", ready"));
	bool asked = false;
	for (size_t i = out_before; i < s.io.out.size(); i++)
		asked = asked || (s.io.out[i].second.h.type == K_RECORD && why_of(s.io.out[i].second) == REC_READY);
	CHECK(asked);
}

// The end of a request (Drop) is told on in the records: a node that its client did not reach learns it from another
// node's, and says so in its own (nothing else of it)
void test_over_told()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request r;
	r.n_gen = 4;
	r.prompt.assign(20, 5);
	n.message(2 * S, request_msg(r, make_attempt(1, -1), 2 * lay.N));
	CHECK(n.requests().count(1) && !n.requests().at(1).over);
	NodeRecord x;
	x.shard = 1;
	x.ready = true;
	x.version = 1ull << 32;
	x.counter = 1;
	RequestStatus st;
	st.req_id = 1;
	st.attempt = make_attempt(1, -1);
	st.over = true;
	x.requests = { st };
	n.message(3 * S, record_msg(x, 1));
	CHECK(n.requests().at(1).over && io.logged("request 1 is over: its client has every token (node 1 says so)"));
	const NodeRecord mine = n.own_record().record(false);
	CHECK(mine.requests.size() == 1 && mine.requests[0].req_id == 1 && mine.requests[0].over && mine.requests[0].done == NO_STATE &&
	      !mine.requests[0].usable);
	NodeRecord back;
	std::vector<ValueName> ns;
	CHECK(unpack_record(pack_record(mine), back, ns) && back.requests.size() == 1 && back.requests[0].over);
}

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
		set_name(m.h, ValueName{ V_TOKEN, 0, 0, M - 1 + k });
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
		set_name(m.h, ValueName{ V_TOKEN, 0, 0, q.M - 1 + k });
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
	CHECK(unpack_names(pulls[0]->second.data, names) && names.size() == 2 && names[0].step == q.M && names[1].step == q.M + 1);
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
		pull.data = pack_names({ ValueName{ V_TOKEN, 0, 0, 3 } });
		x->io.out.clear();
		x->n->message(3 * S, std::move(pull));
		bool asked = false;
		for (const auto &[to, m] : x->io.out) {
			std::vector<ValueName> names;
			asked = asked || (to == x->requester && m.h.type == K_PULL && unpack_names(m.data, names) && names.size() == 1 &&
					  names[0].kind == V_REQ);
		}
		CHECK(asked);
		x->io.out.clear();
		for (uint64_t k = 1; k <= 20; k++)
			x->n->tick(3 * S + k * 100 * MS);
		bool pulled = false;		// of the node of its shard it heard (the mate): it hears no client
		for (const auto &[to, m] : x->io.out) {
			std::vector<ValueName> names;
			pulled = pulled || (to == x->lay.home(x->x) && m.h.type == K_PULL && unpack_names(m.data, names) &&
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
	pull.data = pack_names({ ValueName{ V_REQ, 0, 0, 0 } });
	q.message(2 * S, std::move(pull));
	Request r;
	CHECK(net.of(K_REQUEST).size() == 1 && net.of(K_REQUEST)[0]->first == 6 &&
	      unpack_request(net.of(K_REQUEST)[0]->second.data, r) && r.prompt.size() == 20);
}
