// Tests of a node's invariants (protocol/node/node_checks.h).
#include "tests/protocol/harness.h"
#include "protocol/node/node_checks.h"

using namespace protocol;

namespace {

// a node ready on its home shard of stage 0, a request taken: it holds the empty state and computes the first step
struct ChecksScene {
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	std::unique_ptr<Node> n;
	NodeChecks checks;

	ChecksScene()
	{
		n = std::make_unique<Node>(lay, default_link, set, 0, io, io);
		n->start(1 * S, 1, lay.stores[0]);
		n->loaded(1 * S + 1, n->membership().load_epoch(), true);
		Request r;
		r.requester = 2 * lay.N;
		r.n_gen = 4;
		r.prompt.assign(4, 5);
		n->message(2 * S, request_msg(r, make_attempt(1, -1), r.requester));
	}
	Membership &m() { return ProtocolTest::membership(*n); }
	NodeRequest &c() { return ProtocolTest::requests(*n).at(1); }
	// what the checks say now, one of them saying `what`
	bool says(const char *what)
	{
		bool found = false;
		for (const std::string &b : checks.check(*n))
			found = found || b.find(what) != std::string::npos;
		return found;
	}
};

}	// namespace

void test_node_checks()
{
	{
		ChecksScene s;
		CHECK(s.n->membership().ready() && s.c().state.held() && s.c().computing.on());
		CHECK(s.checks.check(*s.n).empty());
	}
	{	// ready, its weights not loaded
		ChecksScene s;
		ProtocolTest::phase(s.m()) = Membership::Weights::LOADING;
		CHECK(s.says("ready with its weights not loaded"));
	}
	{	// on no shard, holding no client
		ChecksScene s;
		ProtocolTest::shard(s.m()) = -1;
		CHECK(s.says("on shard -1, holding 0 clients"));
	}
	{	// waiting to load a shard again that is not its home
		ChecksScene s;
		ProtocolTest::phase(s.m()) = Membership::Weights::RETRY;
		ProtocolTest::weights(s.m()) = 1;
		ProtocolTest::ready(s.m()) = false;
		CHECK(s.says("waits to load shard 1 again"));
	}
	{	// the client of a request it does not know
		ChecksScene s;
		ProtocolTest::clients(s.m()).insert(9);
		CHECK(s.says("holds the client of request 9, which it does not know"));
	}
	{	// an attempt that went down
		ChecksScene s;
		CHECK(s.checks.check(*s.n).empty());
		s.c().attempt = 0;
		CHECK(s.says("attempt 0 after"));
	}
	{	// over, its state still held
		ChecksScene s;
		s.c().over = true;
		CHECK(s.says("request 1 is over"));
	}
	{	// over, a value still held
		ChecksScene s;
		s.c().values.keep(ValueName{ V_HIDDEN, 0, 0, 0 }, Value{});
		s.c().over = true;
		CHECK(s.says("request 1 is over, yet holds 1 values"));
	}
	{	// a window that went back in the attempt
		ChecksScene s;
		s.c().peers.heard_least_front(2);
		CHECK(s.checks.check(*s.n).empty());
		ProtocolTest::window(s.c().peers) = 1;
		CHECK(s.says("window 1 after 2"));
	}
	{	// an attempt from step 3: a window and a state before its start
		ChecksScene s;
		s.c().attempt = make_attempt(2, 3);
		CHECK(s.says("window -1 before the attempt's start 3"));
		CHECK(s.says("holds a state after step -1, before the attempt's start 3"));
	}
	{	// a state on a node not ready
		ChecksScene s;
		ProtocolTest::ready(s.m()) = false;
		CHECK(s.says("holds a state after step -1, not ready"));
	}
	{	// a step that is not the one after its state
		ChecksScene s;
		ProtocolTest::computing_step(s.c().computing) = 3;
		CHECK(s.says("computes step 3"));
	}
	{	// caught up without catching up
		ChecksScene s;
		ProtocolTest::caught(s.c().state) = true;
		CHECK(s.says("caught up, not catching up"));
	}
}
