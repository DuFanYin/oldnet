// Tests of the output head over every shard (protocol/node/step/step_computation.h, HeadRows).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace base;
using namespace protocol;

// The head over every shard (HEAD_ALLREDUCE), at the last stage: its input, made before the head's all-reduce
// (hidden_out), is kept and multicast to each stage whose partner this shard is (Layout::head_from: stage 0's, rank
// 0); its partial sum of the head waits for those stages' shards' bests: its rows' best, then theirs in shard order,
// pushed to its stage once they are here. The head's all-reduce adds the last stage's shards' partial sums.
void test_head_last_stage()
{
	TestBed b(6);	// shard 2: stage 1's rank 0
	Node &n = *b.n;
	NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
	ProtocolTest::tokens(c.values).clear();	// the step's token not had (test_head_token)
	CHECK(n.lay.head_from(0) == 2);
	std::vector<char> d(14, 1);
	const int32_t shape[2] = { c.shape.M(), c.shape.last() };
	memcpy(d.data(), shape, 8);
	Msg h0 = value_from(ValueName{ V_HIDDEN, 0, 0, 0 }, d, 4);
	h0.h.T = 1;
	for (const Msg &v : pieces_of(std::move(h0), 2))
		n.message(++b.t, Msg(v));
	CHECK(c.computing.on() && c.computing.step() == 0);
	b.io.mc.clear();
	b.io.mc_to.clear();
	n.hidden_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, { 9, 8 });
	const ValueName e0{ V_HIDDEN, 0, 1, 0 };
	CHECK(c.values.has(e0) && c.values.at(e0).data.size() == 14 && c.values.at(e0).data[12] == 9 &&
	      c.values.at(e0).data[13] == 8 && c.values.at(e0).T == 1);
	CHECK(!b.io.mc_to.empty() && std::count(b.io.mc_to.begin(), b.io.mc_to.end(), 0) == (long)b.io.mc_to.size());
	// its rows' best: its partial sum of the head waits for stage 0's shards' (it is their partner)
	b.io.mc_to.clear();
	n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, HEAD_ALLREDUCE, { 12, 0, 0, 0, 0, 0, 0, 0 });
	auto head_of = [](int32_t q) { return ValueName{ V_PARTIAL, HEAD_ALLREDUCE, q, 0 }; };
	CHECK(b.io.mc_to.empty() && !c.values.has(head_of(2)));
	const std::vector<ValueName> w = wanted(c, n.checkpoints().of(c.id), n.membership().facts());
	CHECK(std::count(w.begin(), w.end(), head_of(0)) && std::count(w.begin(), w.end(), head_of(1)) &&
	      std::count(w.begin(), w.end(), head_of(3)) && !std::count(w.begin(), w.end(), head_of(2)));
	// the others' come: shard 3's (its rows' best: the partner of none) from node 7, stage 0's shards' from their nodes
	for (const auto &[q, x] : std::vector<std::pair<int32_t, int>>{ { 3, 7 }, { 1, 5 }, { 0, 4 } }) {
		CHECK(b.io.adds.empty() && b.io.mc_to.empty());
		for (const Msg &v : pieces_of(value_from(head_of(q), { (char)(10 + q), 0, 0, 0, 0, 0, 0, 0 }, x), 2))
			n.message(++b.t, Msg(v));
	}
	CHECK(!b.io.mc_to.empty() && std::count(b.io.mc_to.begin(), b.io.mc_to.end(), 1) == (long)b.io.mc_to.size());
	CHECK(c.values.has(head_of(2)) && c.values.at(head_of(2)).data.size() == 24 && c.values.at(head_of(2)).mine);
	CHECK(b.io.adds.size() == 1 && b.io.adds[0].allreduce == HEAD_ALLREDUCE && b.io.adds[0].partials.size() == 2);
	const std::vector<char> &own = b.io.adds[0].partials[0];
	CHECK(own.size() == 24 && own[0] == 12 && own[8] == 10 && own[16] == 11);
	CHECK(b.io.adds[0].partials[1].size() == 8 && b.io.adds[0].partials[1][0] == 13);
	b.io.give_sums(n, ++b.t);
	for (int q : { 0, 1, 3 })
		CHECK(!c.values.has(head_of(q)));
	StepResult dn;
	dn.has_token = true;
	dn.token = 7;
	n.done(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, std::move(dn));
	CHECK(c.state.done() == 0 && c.values.has(e0));
}

// The head's all-reduce at the last stage, the step's token not had: the node waits for every shard's partial sum of
// the head, or the step's token, which stands for their sum (a node of the last stage that has it runs the step
// without the head, and makes no partial sum of it); none of them is at a dead end. The token comes from a node that
// did the step: the compute side goes on with it, no partial sums added. A step whose token the node has when it
// begins runs without the head.
void test_head_token()
{
	for (const bool had : { false, true }) {
		TestBed b(6);	// shard 2: stage 1's rank 0
		Node &n = *b.n;
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		if (!had)
			ProtocolTest::tokens(c.values).clear();
		std::vector<char> d(14, 1);
		const int32_t shape[2] = { c.shape.M(), c.shape.last() };
		memcpy(d.data(), shape, 8);
		Msg h0 = value_from(ValueName{ V_HIDDEN, 0, 0, 0 }, d, 4);
		h0.h.T = 1;
		h0.h.flags |= FINAL;
		for (const Msg &v : pieces_of(std::move(h0), 2))
			n.message(++b.t, Msg(v));
		CHECK(c.computing.on() && c.computing.step() == 0 && b.io.finals.size() == 1 && b.io.finals[0] == !had);
		if (had)
			continue;
		n.hidden_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, { 9, 8 });
		n.partial_out(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, HEAD_ALLREDUCE, { 12, 0, 0, 0, 0, 0, 0, 0 });
		const ValueName tok{ V_TOKEN, 0, 0, 0 }, h3{ V_PARTIAL, HEAD_ALLREDUCE, 3, 0 }, h0n{ V_PARTIAL, HEAD_ALLREDUCE, 0, 0 };
		const std::vector<ValueName> w = wanted(c, n.checkpoints().of(c.id), n.membership().facts());
		CHECK(std::count(w.begin(), w.end(), tok) && std::count(w.begin(), w.end(), h3) && std::count(w.begin(), w.end(), h0n));
		CHECK(!n.pulling().dead_end(c, h3) && !n.pulling().dead_end(c, h0n));
		b.io.sums.clear();
		n.message(++b.t, value_from(tok, { 70, 0, 0, 0 }, 7));
		CHECK(b.io.adds.empty() && b.io.sums.size() == 1 && b.io.sums[0].size() == 8 && b.io.sums[0][0] == 70);
		CHECK(wanted(c, n.checkpoints().of(c.id), n.membership().facts()).empty() && c.computing.allreduce() < 0);
		StepResult dn;
		dn.has_token = true;
		dn.token = 70;
		b.io.out.clear();
		n.done(++b.t, n.membership().load_epoch(), 1, c.state.version(), 0, std::move(dn));
		CHECK(c.state.done() == 0 && c.values.token_of(0) == 70);
		// the step's token pushed to stage 0's nodes of this rank (node 0) and to the client, each once (one datagram:
		// no parity, though this node, the only one of its shard, pushes it alone)
		std::multiset<int> to;
		for (const auto &[x, m] : b.io.out)
			if (m.h.type == K_VALUE && name_of(m.h) == tok)
				to.insert(x);
		CHECK((to == std::multiset<int>{ 0, 8 }));
	}
}

// The head over every shard, at a stage before the last, of no state: the last stage's input to the head comes
// (taken while its partial sum of the head is to be made); the compute side computes the shard's rows of it, one step
// at a time; the best of them is kept as this node's partial sum of the head and pushed to the nodes of its stage's
// partner (not the stage), and the input goes. Once the last stage has done a step (it has the token), the step's
// input is not taken.
void test_head_other_stage()
{
	// this node holds a state of the request (computing its step 0), or none
	for (const bool held : { true, false }) {
		TestBed b(4);	// shard 0, stage 0
		Node &n = *b.n;
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		b.told(0, 0, false);	// node 0 not usable: node 4 pushes shard 0's values
		b.told(2, 2, true);	// stage 0's partner, shard 2
		b.told(6, 2, true);
		if (!held)
			ProtocolTest::drop_state(n, c);
		CHECK(c.state.held() == held);
		auto input = [&](int32_t step, char x, int src, uint32_t top) {
			std::vector<char> d(14, x);
			const int32_t M = 1, last = 8;
			memcpy(d.data(), &M, 4);
			memcpy(d.data() + 4, &last, 4);
			Msg v = value_from(ValueName{ V_HIDDEN, 0, 1, step }, d, src);
			v.h.T = 1;
			v.h.aux2 = top;
			for (const Msg &p : pieces_of(std::move(v), 2))
				n.message(++b.t, Msg(p));
		};
		const ValueName e0{ V_HIDDEN, 0, 1, 0 }, e1{ V_HIDDEN, 0, 1, 1 }, h0{ V_PARTIAL, HEAD_ALLREDUCE, 0, 0 };
		input(0, 9, 2, 0);
		CHECK(b.io.heads.size() == 1 && b.io.heads[0] == std::make_pair(1u, 0) &&
		      b.io.head_inputs[0] == (std::vector<char>{ 9, 9 }) && c.head.step() == 0);
		input(1, 7, 6, 0);	// taken, its rows computed after step 0's
		CHECK(b.io.heads.size() == 1 && c.values.has(e1));
		b.io.mc.clear();
		b.io.mc_to.clear();
		b.io.out.clear();
		n.head_made(++b.t, n.membership().load_epoch(), 1, 0, { 3, 0, 0, 0, 5, 0, 0, 0 });
		CHECK(c.values.has(h0) && c.values.at(h0).mine && !c.values.has(e0) && n.counts().head_rows_computed == 1);
		std::set<int> to;
		for (const auto &[x, m] : b.io.out)
			if (m.h.type == K_VALUE)
				to.insert(x);
		CHECK(b.io.mc_to.empty() && (to == std::set<int>{ 2, 6 }));
		CHECK(b.io.heads.size() == 2 && b.io.heads[1] == std::make_pair(1u, 1) && b.io.head_inputs[1] == (std::vector<char>{ 7, 7 }));
		input(0, 9, 2, 0);	// made: not taken again
		CHECK(!c.values.has(e0) && b.io.heads.size() == 2);
		// the last stage has done step 1: step 2's input taken, step 1's rows computed still but not given again
		input(2, 4, 2, 2);
		CHECK(c.peers.top_told() == 1 && c.values.has(ValueName{ V_HIDDEN, 0, 1, 2 }) && !takes_head_input(c, 1, n.membership().facts()));
		n.head_made(++b.t, n.membership().load_epoch(), 1, 1, { 3, 0, 0, 0, 5, 0, 0, 0 });
		CHECK(b.io.heads.size() == 3 && b.io.heads[2] == std::make_pair(1u, 2));
		// a tick: of no state, the node takes the attempt's start, the empty state (an attempt from -1), whatever the
		// window still keeps (Get); the head's values stay, and its rows being computed are not given again: they are of
		// no state
		n.tick(b.t += S);
		CHECK(!c.values.has(e1) && c.values.has(ValueName{ V_HIDDEN, 0, 1, 2 }) && c.head.step() == 2 && c.state.held());
		CHECK(b.io.heads.size() == 3u && b.io.heads.back() == std::make_pair(1u, 2));
		CHECK(!n.pulling().dead_end(c, ValueName{ V_HIDDEN, 0, 1, 3 }) && !n.pulling().dead_end(c, ValueName{ V_PARTIAL, HEAD_ALLREDUCE, 1, 3 }));
	}
}

// The head's partial sum of a stage before the last, pulled from a node of its shard before it has it (by a node of
// its stage's partner): promised, of no state, and the last stage's input to the head of that step wanted, pulled at
// once (the node that pulled made it) from the partner's nodes. Of no state too: its rows are of no state, and the tick
// pulls it as it takes the attempt's start
void test_head_promised()
{
	for (const bool held : { true, false }) {
		TestBed b(4);	// shard 0, stage 0
		Node &n = *b.n;
		NodeRequest &c = ProtocolTest::requests(*b.n).at(1);
		if (!held)
			ProtocolTest::drop_state(n, c);
		b.told(2, 2, true);
		b.told(6, 2, true);
		const ValueName h3{ V_PARTIAL, HEAD_ALLREDUCE, 0, 3 }, e3{ V_HIDDEN, 0, 1, 3 };
		b.io.out.clear();
		n.message(++b.t, pull_from({ want(h3, WANT_ALL) }, 6, 0));
		CHECK(c.values.promised(h3));
		const std::vector<ValueName> w = wanted(c, n.checkpoints().of(c.id), n.membership().facts());
		CHECK(std::count(w.begin(), w.end(), e3) == 1 && n.pull_timing().made(c, e3));
		b.io.out.clear();
		n.tick(++b.t);
		bool pulled = false;
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &x_w : ws)
				if (x_w.name == e3)
					pulled = pulled || x == 2 || x == 6;
		CHECK(pulled && c.state.held());
		// its input comes: its rows computed, node 6 told of the partial sum (larger than a datagram: that this node
		// has it), unless the push to the partner went to it
		std::vector<char> d(14, 9);
		const int32_t M = 1, last = 8;
		memcpy(d.data(), &M, 4);
		memcpy(d.data() + 4, &last, 4);
		Msg v = value_from(e3, d, 2);
		v.h.T = 1;
		for (const Msg &p : pieces_of(std::move(v), 2))
			n.message(++b.t, Msg(p));
		CHECK(!b.io.heads.empty() && b.io.heads.back() == std::make_pair(1u, 3));
		b.io.out.clear();
		b.io.mc_to.clear();
		n.head_made(++b.t, n.membership().load_epoch(), 1, 3, { 3, 0, 0, 0, 5, 0, 0, 0 });
		bool told = false;
		for (const auto &[x, m] : b.io.out)
			told = told || (x == 6 && m.h.type == K_VALUE);
		for (const auto &[x, m] : b.io.out)
			if (x == 6 && m.h.type == K_RECORD && why_of(m) == REC_NO) {
				NodeRecord r;
				std::vector<ValueName> names;
				CHECK(read_record(m, r, names));
				for (const ValueName &s : names)
					told = told || (s.kind == (V_PARTIAL | NAME_HAVE) && s.at == 0 && s.step == 3 && s.allreduce == HEAD_ALLREDUCE);
			}
		CHECK(told && !c.values.promised(h3) && n.counts().promises_kept == 1);
	}
}
