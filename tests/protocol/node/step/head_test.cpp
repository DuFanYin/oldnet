// Tests of the output head over every shard (protocol/node/step/head.h, HeadRows).
#include <cstring>

#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// The head over every shard (head_allreduce), at the last stage: its input, made before the head's all-reduce
// (hidden_out), is kept and pushed to the nodes of each stage whose partner this shard is (Layout::head_from: stage 0's,
// rank 0); its partial sum of the head waits for those stages' shards' bests: its rows' best, then theirs in shard order,
// pushed to the nodes of its stage once they are here. The head's all-reduce adds the last stage's shards' partial sums.
TEST(head_last_stage)
{
	TestBed b(6, 2, {});	// shard 2: stage 1's rank 0; the step's token not had (head_token)
	TestNode &n = *b.n;
	const NodeRequest &c = b.c();
	b.told(7, 3, true);	// stage 1's other shard
	auto to_of = [&](const ValueName &v) {	// whom v went to, once the link up has taken all
		b.settle();
		std::set<int> to;
		for (const auto &[x, m] : b.io.of_value(v))
			to.insert(x);
		return to;
	};
	CHECK(n.layout.head_from(0) == 2);
	std::vector<char> d(14, 1);
	const int32_t shape[2] = { c.shape().M(), c.shape().last() };
	memcpy(d.data(), shape, 8);
	Msg h0 = value_from(ValueName{ v_hidden, 0, 0, 0 }, d, 4);
	h0.h.T = 1;
	for (const Msg &v : datagrams(h0, 2))
		n.message(++b.t, Msg(v));
	for (int q : { 0, 1 })	// stage 0's handoff
		n.message(++b.t, handoff_from(q, 0, 0, 1, 4 + q));
	CHECK(c.computing().on() && c.computing().step() == 0);
	b.fresh();
	n.hidden_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, { 9, 8 });
	const ValueName e0{ v_hidden, 0, 1, 0 };
	CHECK(c.values().has(e0) && (*c.values().at(e0).data).size() == 14 && (*c.values().at(e0).data)[12] == 9 &&
	      (*c.values().at(e0).data)[13] == 8 && c.values().at(e0).T == 1);
	CHECK(to_of(e0) == (std::set<int>{ 0, 1, 5 }));	// stage 0's nodes it knows ready
	// its rows' best: its partial sum of the head waits for stage 0's shards' (it is their partner)
	n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, head_allreduce, { 12, 0, 0, 0, 0, 0, 0, 0 });
	auto head_of = [](int32_t q) { return ValueName{ v_partial, head_allreduce, q, 0 }; };
	CHECK(b.io.of_value(head_of(2)).empty() && !c.values().has(head_of(2)));
	const std::vector<ValueName> w = c.wait().values();
	CHECK(std::count(w.begin(), w.end(), head_of(0)) && std::count(w.begin(), w.end(), head_of(1)) &&
	      std::count(w.begin(), w.end(), head_of(3)) && !std::count(w.begin(), w.end(), head_of(2)));
	// the others' come: shard 3's (its rows' best: the partner of none) from node 7, stage 0's shards' from their nodes
	for (const auto &[q, x] : std::vector<std::pair<int32_t, int>>{ { 3, 7 }, { 1, 5 }, { 0, 4 } }) {
		CHECK(b.io.adds.empty() && b.io.of_value(head_of(2)).empty());
		for (const Msg &v : datagrams(value_from(head_of(q), { (char)(10 + q), 0, 0, 0, 0, 0, 0, 0 }, x), 2))
			n.message(++b.t, Msg(v));
	}
	CHECK(to_of(head_of(2)) == (std::set<int>{ 7 }));	// its stage's other node
	CHECK(c.values().has(head_of(2)) && (*c.values().at(head_of(2)).data).size() == 24 && c.values().at(head_of(2)).mine);
	CHECK(b.io.adds.size() == 1 && b.io.adds[0].allreduce == head_allreduce && b.io.adds[0].partials.size() == 2);
	const std::vector<char> &own = b.io.adds[0].partials[0];
	CHECK(own.size() == 24 && own[0] == 12 && own[8] == 10 && own[16] == 11);
	CHECK(b.io.adds[0].partials[1].size() == 8 && b.io.adds[0].partials[1][0] == 13);
	b.io.give_sums(n, ++b.t);
	for (int q : { 0, 1, 3 })
		CHECK(!c.values().has(head_of(q)));
	StepResult dn;
	dn.has_token = true;
	dn.token = 7;
	n.done(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, std::move(dn));
	CHECK(c.kv_cache().done() == 0 && c.values().has(e0));
}

// The head's all-reduce at the last stage, the step's token not had: the node waits for every shard's partial sum of
// the head, or the step's token, which stands for their sum (a node of the last stage that has it runs the step
// without the head, and makes no partial sum of it); none of them is lost. The token comes from a node that
// did the step: the compute side goes on with it, no partial sums added. A step whose token the node has when it
// begins runs without the head.
TEST(head_token)
{
	for (const bool had : { false, true }) {
		TestBed b(6, 2, had ? std::vector<int32_t>{ 70 } : std::vector<int32_t>{});	// shard 2: stage 1's rank 0
		TestNode &n = *b.n;
		const NodeRequest &c = b.c();
		std::vector<char> d(14, 1);
		const int32_t shape[2] = { c.shape().M(), c.shape().last() };
		memcpy(d.data(), shape, 8);
		Msg h0 = value_from(ValueName{ v_hidden, 0, 0, 0 }, d, 4);
		h0.h.T = 1;
		h0.h.flags |= final_flag;
		for (const Msg &v : datagrams(h0, 2))
			n.message(++b.t, Msg(v));
		for (int q : { 0, 1 })	// stage 0's handoff
			n.message(++b.t, handoff_from(q, 0, 0, 1, 4 + q));
		CHECK(c.computing().on() && c.computing().step() == 0 && b.io.finals.size() == 1 && b.io.finals[0] == !had);
		if (had)
			continue;
		n.hidden_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, { 9, 8 });
		n.partial_out(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, head_allreduce, { 12, 0, 0, 0, 0, 0, 0, 0 });
		const ValueName tok{ v_token, 0, 0, 0 }, h3{ v_partial, head_allreduce, 3, 0 }, h0n{ v_partial, head_allreduce, 0, 0 };
		const std::vector<ValueName> w = c.wait().values();
		CHECK(std::count(w.begin(), w.end(), tok) && std::count(w.begin(), w.end(), h3) && std::count(w.begin(), w.end(), h0n));
		CHECK(!c.wait().lost() && !b.io.logged("a lost value"));
		b.io.sums.clear();
		n.message(++b.t, value_from(tok, { 70, 0, 0, 0 }, 7));
		CHECK(b.io.adds.empty() && b.io.sums.size() == 1 && b.io.sums[0].size() == 8 && b.io.sums[0][0] == 70);
		CHECK(c.wait().values().empty() && c.computing().allreduce() < 0);
		StepResult dn;
		dn.has_token = true;
		dn.token = 70;
		b.fresh();
		n.done(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, std::move(dn));
		CHECK(c.kv_cache().done() == 0 && c.values().token_of(0) == 70);
		// the step's token pushed to stage 0's nodes of this rank (node 0), twice (one datagram, no parity: this node, the
		// only one of its shard, sends its copy too, after the rest), and to the coordinator once
		std::multiset<int> to;
		for (const auto &[x, m] : b.io.sent())
			if (m.h.type == MsgKind::value && name_of(m.h) == tok)
				to.insert(x);
		CHECK((to == std::multiset<int>{ 0, 0, 8 }));
	}
}

// The head over every shard, at a stage before the last, of no KV cache: the last stage's input to the head comes
// (taken while its partial sum of the head is to be made); the compute side computes the shard's rows of it, one step
// at a time; the best of them is kept as this node's partial sum of the head and pushed to the nodes of its stage's
// partner (not the stage), and the input goes. Once the last stage has done a step (it has the token), the step's
// input is not taken.
TEST(head_other_stage)
{
	// this node holds a KV cache of the request (computing its step 0), or none
	for (const bool held : { true, false }) {
		TestBed b(4);	// shard 0, stage 0
		TestNode &n = *b.n;
		const NodeRequest &c = b.c();
		b.told(0, 0, false);	// node 0 unable to progress: node 4 pushes shard 0's values
		b.told(2, 2, true);	// stage 0's partner, shard 2
		b.told(6, 2, true);
		if (!held)	// the compute side lost it
			n.kv_cache_lost(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version());
		CHECK(c.kv_cache().held() == held);
		auto input = [&](int32_t step, char x, int src, uint32_t top) {
			std::vector<char> d(14, x);
			const int32_t M = 1, last = 8;
			memcpy(d.data(), &M, 4);
			memcpy(d.data() + 4, &last, 4);
			Msg v = value_from(ValueName{ v_hidden, 0, 1, step }, d, src);
			v.h.T = 1;
			v.h.aux2 = top;
			for (const Msg &p : datagrams(v, 2))
				n.message(++b.t, Msg(p));
		};
		const ValueName e0{ v_hidden, 0, 1, 0 }, e1{ v_hidden, 0, 1, 1 }, h0{ v_partial, head_allreduce, 0, 0 };
		input(0, 9, 2, 0);
		CHECK(b.io.heads.size() == 1 && b.io.heads[0] == std::make_pair(1u, 0) &&
		      b.io.head_inputs[0] == (std::vector<char>{ 9, 9 }) && c.head().step() == 0);
		input(1, 7, 6, 0);	// taken, its rows computed after step 0's
		CHECK(b.io.heads.size() == 1 && c.values().has(e1));
		b.fresh();
		n.head_made(++b.t, n.assignment().load_epoch(), 1, 0, { 3, 0, 0, 0, 5, 0, 0, 0 });
		CHECK(c.values().has(h0) && c.values().at(h0).mine && !c.values().has(e0) && n.counts().head_rows_computed == 1);
		std::set<int> to;
		for (const auto &[x, m] : b.io.sent())
			if (m.h.type == MsgKind::value)
				to.insert(x);
		// with no KV cache too: its record says it can progress (nothing it needs is lost), and it takes itself by its
		// record as the others do, in the group (node 0 not)
		CHECK((to == std::set<int>{ 2, 6 }));
		CHECK(b.io.heads.size() == 2 && b.io.heads[1] == std::make_pair(1u, 1) && b.io.head_inputs[1] == (std::vector<char>{ 7, 7 }));
		input(0, 9, 2, 0);	// made: not taken again
		CHECK(!c.values().has(e0) && b.io.heads.size() == 2);
		// the last stage has done step 1: step 2's input taken, step 1's rows computed still but not given again
		input(2, 4, 2, 2);
		CHECK(c.heard.peers.last_stage_progress(c.attempt()) == 1 && c.values().has(ValueName{ v_hidden, 0, 1, 2 }) && !takes_head_input(c, 1, n.assignment().context()));
		n.head_made(++b.t, n.assignment().load_epoch(), 1, 1, { 3, 0, 0, 0, 5, 0, 0, 0 });
		CHECK(b.io.heads.size() == 3 && b.io.heads[2] == std::make_pair(1u, 2));
		// a tick: of no KV cache, the node takes the attempt's start, the empty KV cache (an attempt from -1), whatever
		// retention still keeps (The attempt's start); the head's values stay, and its rows being computed are not given again: they are of
		// no KV cache
		n.tick(b.t += S);
		CHECK(!c.values().has(e1) && c.values().has(ValueName{ v_hidden, 0, 1, 2 }) && c.head().step() == 2 && c.kv_cache().held());
		CHECK(b.io.heads.size() == 3u && b.io.heads.back() == std::make_pair(1u, 2));
		CHECK(!c.wait().lost() && !b.io.logged("a lost value"));	// step 3's input and the head's partial sums
	}
}

// The head's partial sum of a stage before the last, pulled from a node of its shard before it has it (by a node of
// its stage's partner): promised, of no KV cache, and the last stage's input to the head of that step wanted, pulled at
// once (the node that pulled made it) from the partner's nodes. Of no KV cache too: its rows are of no KV cache, and the tick
// pulls it as it takes the attempt's start
TEST(head_promised)
{
	for (const bool held : { true, false }) {
		TestBed b(4);	// shard 0, stage 0
		TestNode &n = *b.n;
		const RequestDelivery &d = b.d();
		const NodeRequest &c = d.request;
		if (!held)	// the compute side lost it
			n.kv_cache_lost(++b.t, n.assignment().load_epoch(), 1, c.kv_cache().version());
		b.told(2, 2, false);	// node 6 first of the partner's nodes, node 0's to push to
		b.told(6, 2, true);
		const ValueName h3{ v_partial, head_allreduce, 0, 3 }, e3{ v_hidden, 0, 1, 3 };
		b.fresh();
		n.message(++b.t, pull_from({ want(h3, PullMode::all) }, 6, 0));
		CHECK(promised_to(d, h3).count(6));
		b.fresh();
		n.tick(++b.t);	// made: pulled at once, not after waiting for it
		CHECK(std::count(c.wait().values().begin(), c.wait().values().end(), e3) == 1);
		bool pulled = false;
		for (const auto &[x, ws] : pulls_of(b.io))
			for (const PullItem &x_w : ws)
				if (x_w.name == e3)
					pulled = pulled || x == 2 || x == 6;
		CHECK(pulled && c.kv_cache().held());
		// its input comes: its rows computed, node 6 told of the partial sum (larger than a datagram: that this node
		// has it), unless the push to the partner went to it
		std::vector<char> in(14, 9);
		const int32_t M = 1, last = 8;
		memcpy(in.data(), &M, 4);
		memcpy(in.data() + 4, &last, 4);
		Msg v = value_from(e3, in, 2);
		v.h.T = 1;
		for (const Msg &p : datagrams(v, 2))
			n.message(++b.t, Msg(p));
		CHECK(!b.io.heads.empty() && b.io.heads.back() == std::make_pair(1u, 3));
		b.fresh();
		n.head_made(++b.t, n.assignment().load_epoch(), 1, 3, { 3, 0, 0, 0, 5, 0, 0, 0 });
		b.settle();
		bool told = false;
		for (const auto &[x, m] : b.io.sent())
			told = told || (x == 6 && m.h.type == MsgKind::value);
		for (const auto &[x, m] : b.io.sent())
			if (x == 6 && m.h.type == MsgKind::record && why_of(m) == rec_no) {
				NodeRecord r;
				std::vector<ValueName> names;
				CHECK(read_record(m, r, names));
				for (const ValueName &s : names)
					told = told || (s.kind == (v_partial | name_have) && s.at == 0 && s.step == 3 && s.allreduce == head_allreduce);
			}
		CHECK(told && promised_to(d, h3).empty() && n.counts().promises_fulfilled == 1);
	}
}
