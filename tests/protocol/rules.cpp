// The rules of the integrated model (protocol/node: evidence.h, need.h, hold_rule.h, drop_rule.h) against the model
// itself: its definitions (spec/integrated/Integrated.tla) written out word for word over a small world (World, the
// oracle), and each node's evidence of that world (build_evidence) given to the rules. In random worlds what the model
// says is needed the rules say is too (they say more only where what a node heard of another shard is less than the
// model knows), and where what it heard says all the model's Uses says, they agree on everything. Then worlds of the
// model's own runs, written out: a step going on, a shard starting over from a checkpoint, the stage before starting
// over too, two shards a stage, the request ended.
#include <algorithm>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "tests/protocol/harness.h"

#include "protocol/node/drop_rule.h"
#include "protocol/node/evidence.h"
#include "protocol/node/hold_rule.h"
#include "protocol/node/need.h"

using namespace protocol;

namespace {

// a value of the model: a stage's sum <<"sum", g, i>>, or a shard's partial sum <<"part", q, i>>
struct Val {
	bool sum = false;
	int a = 0, i = 0;
	auto operator<=>(const Val &) const = default;
};
Val Sum(int g, int i) { return Val{ true, g, i }; }
Val Part(int q, int i) { return Val{ false, q, i }; }

enum Status { UP, DEAD, GONE, HIDDEN };

// The model's world (its variables, the ghosts and the counters aside) and its definitions, as the spec says them
struct World {
	int G = 1, P = 1, N = 1, L = 1;
	std::set<int> CP;
	std::vector<Status> status;
	std::vector<int> shard;
	std::vector<std::set<int>> sts;
	std::vector<std::set<Val>> vals;
	std::vector<std::set<std::pair<int, int>>> sto;
	int ct = 0, fr = -1;
	std::set<int> role;

	World(int G_, int P_, int N_, int L_) : G(G_), P(P_), N(N_), L(L_), status(N_, UP), shard(N_), sts(N_), vals(N_), sto(N_)
	{
		for (int n = 0; n < N; n++)
			shard[n] = n % (G * P);
	}
	int S() const { return G * P; }
	int stage(int q) const { return q / P; }
	bool believed(int n) const { return status[n] == UP || status[n] == DEAD; }
	bool up(int n) const { return status[n] == UP; }
	bool serves(int n, int q) const { return shard[n] == q && !role.count(n); }
	bool ended() const { return ct == L; }
	int front(int q) const
	{
		int m = -1;
		for (int n = 0; n < N; n++) {
			if (!believed(n))
				continue;
			if (serves(n, q))
				for (int k : sts[n])
					if (k >= 0 && k < L)
						m = std::max(m, k);
			for (const auto &[q2, c] : sto[n])
				if (q2 == q && CP.count(c))
					m = std::max(m, c);
		}
		return m;
	}
	bool held_up(Val v) const
	{
		for (int n = 0; n < N; n++)
			if (up(n) && vals[n].count(v))
				return true;
		return false;
	}
	bool state_available(int q, int k) const
	{
		if (k == -1)
			return true;
		for (int m = 0; m < N; m++)
			if (up(m) && ((serves(m, q) && sts[m].count(k)) || sto[m].count({ q, k })))
				return true;
		return false;
	}
	int start_state_of(int q, int j) const
	{
		for (int k = j - 1; k >= -1; k--)
			if (state_available(q, k))
				return k;
		return -1;
	}
	bool needed_sum(int g, int k) const
	{
		if (ended())
			return false;
		if (g == G - 1 && k >= ct)
			return true;
		if (g != G - 1)
			for (int q = (g + 1) * P; q < (g + 2) * P; q++)
				if (uses(q, k, k))
					return true;
		if (P > 1)
			for (int q = g * P; q < (g + 1) * P; q++)
				if (uses(q, k, k + 1))
					return true;
		return false;
	}
	bool wanted_sum(int g, int k) const { return needed_sum(g, k) && !held_up(Sum(g, k)); }
	bool needed_part(int q, int k) const { return wanted_sum(stage(q), k); }
	bool must_make(int q, int k) const { return k >= 0 && k < L && needed_part(q, k) && !held_up(Part(q, k)); }
	bool uses(int q, int k, int j0) const
	{
		if (front(q) < k)
			return true;
		for (int j = std::max(j0, 0); j < L; j++)
			if (must_make(q, j) && start_state_of(q, j) < k)
				return true;
		return false;
	}
	int min_w(int q) const	// the earliest step shard q must make (-2: none)
	{
		for (int j = 0; j < L; j++)
			if (must_make(q, j))
				return j;
		return -2;
	}
	bool must_start_over(int q) const
	{
		const int j = min_w(q);
		if (j < 0)
			return false;
		bool served = false;
		for (int n = 0; n < N; n++)
			served = served || (up(n) && serves(n, q));
		if (!served)
			return false;
		const int a = start_state_of(q, j);
		for (int n = 0; n < N; n++)
			if (up(n) && serves(n, q) && sts[n].count(a))
				return false;
		return true;
	}
	bool no_shard_must_start_over() const
	{
		for (int q = 0; q < S(); q++)
			if (must_start_over(q))
				return false;
		return true;
	}
	bool needed(Val v) const { return v.sum ? needed_sum(v.a, v.i) : needed_part(v.a, v.i); }
	int newest(int n) const { return sts[n].empty() ? -2 : *sts[n].rbegin(); }
	bool step_toward_must_make_or_front(int n, int i) const
	{
		const int q = shard[n];
		for (int j = 0; j < i; j++)
			if (must_make(q, j))
				return false;
		for (int j = i; j < L; j++)
			if (must_make(q, j) && start_state_of(q, j) == i - 1)
				return true;
		return i <= front(q) && !sts[n].empty() && i - 1 == newest(n);
	}
	bool catch_up(int n) const
	{
		const int q = shard[n], f = front(q);
		if (!(f > newest(n) && state_available(q, f)))
			return false;
		for (int j = 0; j < L && j <= f; j++)
			if (must_make(q, j))
				return false;
		return true;
	}
	bool must_keep(int n, Val v) const
	{
		if (ended())
			return false;
		return needed(v) || (!v.sum && sts[n].count(v.i - 1) && !sts[n].count(v.i));
	}
	std::vector<Val> values() const
	{
		std::vector<Val> out;
		for (int i = 0; i < L; i++) {
			for (int g = 0; g < G; g++)
				out.push_back(Sum(g, i));
			if (P > 1)
				for (int q = 0; q < S(); q++)
					out.push_back(Part(q, i));
		}
		return out;
	}
};

// What node n's evidence says of world w, all heard: every shard's front, start and whether it must start over as the
// model has them; of its shard the states and checkpoints that can be had, of its stage the sums and of its shard the
// partial sums held
Evidence build_evidence(const World &w, int n)
{
	Evidence ev;
	ev.G = w.G;
	ev.P = w.P;
	ev.steps = w.L;
	ev.collected = w.ct;
	ev.ended = w.ended();
	ev.common = w.fr;
	for (int q = 0; q < w.S(); q++) {
		ev.front.push_back(w.front(q));
		const int j = w.min_w(q);
		ev.start_state.push_back(j < 0 ? NO_STATE : w.start_state_of(q, j));
		ev.must_start_over.push_back(w.must_start_over(q));
	}
	const int q = w.shard[n], g = w.stage(q);
	ev.shard = q;
	ev.mine = w.sts[n].empty() ? NO_STATE : *w.sts[n].rbegin();
	for (int m = 0; m < w.N; m++) {
		if (!w.up(m))
			continue;
		if (w.serves(m, q))
			ev.memory.insert(w.sts[m].begin(), w.sts[m].end());
		for (const auto &[q2, c] : w.sto[m])
			if (q2 == q)
				ev.storage.insert(c);
	}
	for (int k = 0; k < w.L; k++) {
		if (w.held_up(Sum(g, k)))
			ev.sums.insert(k);
		if (w.held_up(Part(q, k)))
			ev.parts.insert(k);
	}
	return ev;
}

// the code's names of a model's value: a sum is what its stage hands on (the token, of the last stage) and the sum of its
// all-reduce; a partial sum is the partial sum of its all-reduce
std::vector<ValueName> names_of(const World &w, Val v)
{
	if (!v.sum)
		return { ValueName{ V_PARTIAL, 0, v.a, v.i } };
	const ValueName handed = v.a == w.G - 1 ? ValueName{ V_TOKEN, 0, 0, v.i } : ValueName{ V_HIDDEN, 0, v.a, v.i };
	if (w.P < 2)
		return { handed };
	return { handed, ValueName{ V_SUM, 0, v.a, v.i } };
}

// what node n's evidence says of each other shard is all the model's Uses says of it: from the lower of its front and
// its start on it uses a step's values, at either j0 the model asks
bool heard_all(const World &w, const Evidence &ev, int n)
{
	for (int q = 0; q < w.S(); q++) {
		if (q == w.shard[n])
			continue;
		const int32_t used_after = ev.start_state[q] == NO_STATE ? ev.front[q] : std::min(ev.front[q], ev.start_state[q]);
		for (int k = -1; k <= w.L; k++)
			if (w.uses(q, k, k) != (k > used_after) || w.uses(q, k, k + 1) != (k > used_after))
				return false;
	}
	return true;
}

World random_world(std::mt19937 &r)
{
	auto u = [&](int n) { return (int)(r() % (uint32_t)n); };
	const int G = 1 + u(3), P = 1 + u(2), L = 3 + u(3);
	World w(G, P, G * P + u(3), L);
	for (int k = 1; k < L; k += 2)
		if (u(3))
			w.CP.insert(k);
	const std::vector<Val> all = w.values();
	for (int n = 0; n < w.N; n++) {
		w.status[n] = u(10) < 7 ? UP : (Status)(1 + u(3));
		if (u(4) == 0)
			w.shard[n] = u(w.S());
		const int states = u(3);
		for (int k = 0; k < states; k++)
			w.sts[n].insert(u(L + 1) - 1);
		for (const Val &v : all)
			if (u(5) == 0)
				w.vals[n].insert(v);
		for (int q = 0; q < w.S(); q++)
			for (int c : w.CP)
				if (u(7) == 0)
					w.sto[n].insert({ q, c });
	}
	w.ct = u(L + 1);
	if (!w.CP.empty() && u(2))
		w.fr = *w.CP.begin();
	return w;
}

// Of node n of world w: what the rules say where the model says it (more: where a rule says more than the model, as
// allowed; equal: it must say the same), each failure said once
struct Compare {
	int more = 0, worlds = 0, nodes = 0, exact = 0, bad = 0;
	void fail(const char *what, const World &w, int n, int k)
	{
		if (bad++ < 6)
			fprintf(stderr, "rules: %s differs from the model at node %d step %d (G=%d P=%d L=%d ct=%d)\n", what, n, k,
				w.G, w.P, w.L, w.ct);
	}
	// the model says so => the rule does; equal: and the other way round
	void at_least(const char *what, const World &w, int n, int k, bool model, bool rule, bool equal)
	{
		if (model && !rule)
			fail(what, w, n, k);
		else if (rule && !model) {
			more++;
			if (equal)
				fail(what, w, n, k);
		}
	}
	void node(const World &w, int n)
	{
		const Evidence ev = build_evidence(w, n);
		const Need need(ev);
		const int q = w.shard[n], g = w.stage(q);
		const bool equal = heard_all(w, ev, n);
		nodes++;
		exact += equal;
		for (int k = -1; k <= w.L; k++) {
			at_least("needed_sum", w, n, k, w.needed_sum(g, k), need.needed_sum(k), equal);
			at_least("must_make", w, n, k, w.must_make(q, k), need.must_make(k), equal);
		}
		for (const Val &v : w.values()) {
			const bool here = w.vals[n].count(Sum(w.stage(v.a), v.i)) != 0;
			bool rule = false, kept = false;
			for (const ValueName &x : names_of(w, v)) {
				rule = rule || need.needed(x, !v.sum && here);
				kept = kept || must_keep(ev, need, x, !v.sum && here);
			}
			// a partial sum of this node's stage is needed exactly when the model says; a sum, and what is handed on,
			// as the code's values are used (the sums of a step also while its shard must make it)
			const bool part_here = !v.sum && w.stage(v.a) == g;
			at_least("needed", w, n, v.i, w.needed(v), rule, equal && part_here);
			if (w.vals[n].count(v) && w.sts[n].size() <= 1)
				at_least("must_keep", w, n, v.i, w.must_keep(n, v), kept, equal && part_here);
		}
		if (!equal)
			return;
		if (must_start_over(ev, need) != w.must_start_over(q))
			fail("must_start_over", w, n, -1);
		if (no_shard_must_start_over(ev, need) != w.no_shard_must_start_over())
			fail("no_shard_must_start_over", w, n, -1);
		if (catch_up(ev, need) != w.catch_up(n))
			fail("catch_up", w, n, -1);
		for (int i = 0; i <= w.L; i++)
			if (step_toward_must_make_or_front(ev, need, i) != w.step_toward_must_make_or_front(n, i))
				fail("step_toward_must_make_or_front", w, n, i);
	}
};

}	// namespace

// Random worlds: what the model needs, the rules need; told all, they agree
void test_rules_random()
{
	std::mt19937 r(20261217);
	Compare c;
	for (int t = 0; t < 4000; t++) {
		const World w = random_world(r);
		c.worlds++;
		for (int n = 0; n < w.N; n++)
			if (w.up(n) && !w.role.count(n))
				c.node(w, n);
	}
	printf("rules: %d worlds, %d nodes (%d told all the model's Uses); the rules said more than the model %d times\n",
	       c.worlds, c.nodes, c.exact, c.more);
	CHECK(c.bad == 0);
	CHECK(c.exact > c.nodes / 4);	// the agreement is tested often enough
}

// Two stages of one shard, going on: stage 0 has done step 3, stage 1 step 2, the client has the tokens of steps 0..2
void test_rules_going_on()
{
	World w(2, 1, 2, 6);
	w.sts[0] = { 3 };
	w.sts[1] = { 2 };
	w.vals[0] = { Sum(0, 3) };
	w.vals[1] = { Sum(1, 2) };
	w.ct = 3;
	const Evidence e0 = build_evidence(w, 0), e1 = build_evidence(w, 1);
	const Need n0(e0), n1(e1);
	CHECK(n0.needed(ValueName{ V_HIDDEN, 0, 0, 3 }, false));	// stage 1 has not used it
	CHECK(!n0.needed(ValueName{ V_HIDDEN, 0, 0, 2 }, false));	// it has
	CHECK(!n0.must_make(3) && n0.must_make(4) && n0.first_make(0) == 4);	// what it hands on of step 3 is held
	CHECK(step_toward_must_make_or_front(e0, n0, 4) && !step_toward_must_make_or_front(e0, n0, 5) && !must_start_over(e0, n0) && no_shard_must_start_over(e0, n0));
	CHECK(n1.must_make(3) && n1.first_make(0) == 3 && step_toward_must_make_or_front(e1, n1, 3));
	CHECK(!n1.needed(ValueName{ V_TOKEN, 0, 0, 2 }, false) && n1.needed(ValueName{ V_TOKEN, 0, 0, 3 }, false));
}

// Stage 1's only node is gone; another is assigned to its shard, its memory empty; node 0's storage holds shard 1's
// checkpoint after step 1. Stage 0, at step 4, still holds what it handed on of steps 2..4: shard 1 starts over from
// the checkpoint, and stage 0 keeps those and waits meanwhile.
void test_rules_start_over()
{
	World w(2, 1, 3, 6);
	w.CP = { 1, 3 };
	w.status[1] = GONE;
	w.shard[2] = 1;
	w.sts[0] = { 4 };
	w.vals[0] = { Sum(0, 2), Sum(0, 3), Sum(0, 4) };
	w.sto[0] = { { 1, 1 } };
	w.ct = 2;
	const Evidence e0 = build_evidence(w, 0), e2 = build_evidence(w, 2);
	const Need n0(e0), n2(e2);
	CHECK(e2.front[1] == 1 && n2.first_make(0) == 2 && e2.start_state_of(2) == 1);
	CHECK(must_start_over(e2, n2) && !no_shard_must_start_over(e2, n2));
	for (int32_t k = 2; k <= 4; k++)
		CHECK(n0.needed(ValueName{ V_HIDDEN, 0, 0, k }, false) && !n0.must_make(k));
	CHECK(!n0.needed(ValueName{ V_HIDDEN, 0, 0, 1 }, false));
	CHECK(e0.must_start_over[1] && !no_shard_must_start_over(e0, n0) && step_toward_must_make_or_front(e0, n0, 5));	// it may, once no shard must start over
}

// The same, but stage 0 kept nothing of steps 2..4: it must make them again, and its node holds only the state after
// step 4: shard 0 starts over too, from its own checkpoint after step 1
void test_rules_stage_before()
{
	World w(2, 1, 3, 6);
	w.CP = { 1, 3 };
	w.status[1] = GONE;
	w.shard[2] = 1;
	w.sts[0] = { 4 };
	w.sto[0] = { { 0, 1 }, { 1, 1 } };
	w.ct = 2;
	const Evidence e0 = build_evidence(w, 0);
	const Need n0(e0);
	CHECK(n0.must_make(2) && n0.must_make(3) && n0.must_make(4) && n0.first_make(0) == 2);
	CHECK(e0.start_state_of(2) == 1 && must_start_over(e0, n0) && !step_toward_must_make_or_front(e0, n0, 5));
}

// One stage of two shards, each having done step 1 and made its partial sum of step 2; the node of shard 1 goes and a
// node with an empty memory takes its place: shard 1 must make step 2 again, from the empty state (nothing else of it
// can be had), and shard 0 keeps its partial sum of step 2 meanwhile
void test_rules_two_shards()
{
	World w(1, 2, 3, 4);
	w.sts[0] = { 1 };
	w.sts[1] = { 1 };
	w.vals[0] = { Part(0, 2) };
	w.vals[1] = { Part(1, 2) };
	w.ct = 2;
	{
		const Evidence e0 = build_evidence(w, 0);
		const Need n0(e0);
		CHECK(n0.wanted_sum(2) && !n0.must_make(2) && n0.first_make(0) == 3);
		CHECK(step_toward_must_make_or_front(e0, n0, 2) && must_keep(e0, n0, ValueName{ V_PARTIAL, 0, 0, 2 }, false));
	}
	w.status[1] = GONE;
	w.shard[2] = 1;
	const Evidence e0 = build_evidence(w, 0), e2 = build_evidence(w, 2);
	const Need n0(e0), n2(e2);
	CHECK(n2.must_make(2) && e2.start_state_of(2) == -1 && must_start_over(e2, n2));
	CHECK(e0.must_start_over[1] && !no_shard_must_start_over(e0, n0) && must_keep(e0, n0, ValueName{ V_PARTIAL, 0, 0, 2 }, false));
}

// The request ended: nothing is needed, kept or made, and no checkpoint stays
void test_rules_ended()
{
	World w(2, 2, 4, 3);
	w.CP = { 1 };
	for (int n = 0; n < 4; n++) {
		w.sts[n] = { 2 };
		w.vals[n] = { Sum(w.stage(w.shard[n]), 2), Part(w.shard[n], 2) };
	}
	w.ct = 3;
	const Evidence e = build_evidence(w, 1);
	const Need n(e);
	CHECK(n.first_make(0) == NO_STATE && !n.needed_sum(2) && !must_start_over(e, n) && !step_toward_must_make_or_front(e, n, 3));
	CHECK(!must_keep(e, n, ValueName{ V_PARTIAL, 0, 1, 2 }, false) && !n.needed(ValueName{ V_REQ, 0, 0, 0 }, false));
	CHECK(!storage_keeps_checkpoint(e, 1));
}
