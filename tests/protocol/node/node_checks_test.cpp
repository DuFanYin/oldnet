// Tests of a node's invariants (protocol/node/node_checks.h).
#include "tests/protocol/harness.h"
#include "protocol/node/node_checks.h"

using namespace protocol;

namespace {

// a node ready on its home shard of stage 0, a request taken: it holds the empty KV cache and computes the first step.
// The checks are tried on its facts (NodeObservation), each case with one of them made what no event makes.
struct ChecksScene {
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	std::unique_ptr<Node> n;
	NodeChecks checks;
	NodeObservation f;

	ChecksScene()
	{
		n = std::make_unique<Node>(layout, default_link, set, 0, io, io, io, io);
		n->start(1 * S, 1, layout.stores[0]);
		n->loaded(1 * S + 1, n->assignment().load_epoch(), true);
		Request r;
		r.requester = 2 * layout.N;
		r.n_gen = 4;
		r.prompt.assign(4, 5);
		n->message(2 * S, request_msg(r, make_attempt(1, -1), r.requester));
		f = observe(*n);
	}
	NodeObservation::Request &c() { return f.requests.at(1); }
	// what the checks say of the facts now, one of them saying `what`
	bool says(const char *what)
	{
		bool found = false;
		for (const std::string &b : checks.check(f))
			found = found || b.find(what) != std::string::npos;
		return found;
	}
};

}	// namespace

TEST(node_checks)
{
	{
		ChecksScene s;
		CHECK(s.n->assignment().ready() && s.n->requests().at(1).request.kv_cache().held() && s.n->requests().at(1).request.computing().on());
		CHECK(s.checks.check(*s.n).empty() && s.checks.check(s.f).empty());
	}
	{	// ready, its weights not loaded
		ChecksScene s;
		s.f.weights_phase = Assignment::Weights::loading;
		CHECK(s.says("ready with its weights not loaded"));
	}
	{	// on no shard, holding no coordinator
		ChecksScene s;
		s.f.shard = -1;
		CHECK(s.says("on shard -1, holding 0 coordinators"));
	}
	{	// waiting to load a shard again that is not its home
		ChecksScene s;
		s.f.weights_phase = Assignment::Weights::retry;
		s.f.weights = 1;
		s.f.ready = false;
		CHECK(s.says("waits to load shard 1 again"));
	}
	{	// the coordinator of a request it does not know
		ChecksScene s;
		s.f.coordinators.insert(9);
		CHECK(s.says("holds the coordinator of request 9, which it does not know"));
	}
	{	// pushing's bookkeeping of a request the node does not have
		ChecksScene s;
		s.f.pushing_kept.insert(9);
		CHECK(s.says("pushing keeps something of request 9, which it does not know"));
	}
	{	// the policies' of a request the node does not have
		ChecksScene s;
		s.f.policies_kept.insert(9);
		CHECK(s.says("the policies keep something of request 9, which it does not know"));
	}
	{	// an attempt that went down
		ChecksScene s;
		CHECK(s.checks.check(s.f).empty());
		s.c().attempt = 0;
		CHECK(s.says("attempt 0 after"));
	}
	{	// over, its KV cache still held
		ChecksScene s;
		s.c().over = true;
		CHECK(s.says("request 1 is over"));
	}
	{	// over, a value still held
		ChecksScene s;
		s.c().values = 1;
		s.c().over = true;
		CHECK(s.says("request 1 is over, yet holds 1 values"));
	}
	{	// a low watermark that went back in the attempt
		ChecksScene s;
		s.c().low_watermark = 2;
		CHECK(s.checks.check(s.f).empty());
		s.c().low_watermark = 1;
		CHECK(s.says("low watermark 1 after 2"));
	}
	{	// an attempt from step 3: a low watermark and a KV cache before its start
		ChecksScene s;
		s.c().attempt = make_attempt(2, 3);
		CHECK(s.says("low watermark -1 before the attempt's start 3"));
		CHECK(s.says("holds a KV cache after step -1, before the attempt's start 3"));
	}
	{	// a KV cache on a node not ready
		ChecksScene s;
		s.f.ready = false;
		CHECK(s.says("holds a KV cache after step -1, not ready"));
	}
	{	// a step that is not the one after its KV cache
		ChecksScene s;
		s.c().computing_step = 3;
		CHECK(s.says("computes step 3"));
	}
	{	// caught up without catching up
		ChecksScene s;
		s.c().caught_up = true;
		CHECK(s.says("caught up, not catching up"));
	}
}
