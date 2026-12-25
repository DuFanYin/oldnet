// Tests of the moments a fault can be aimed at (simulator/cluster/moments.h) and of the faults aimed at them
// (simulator/cluster/faults.h): the decisions seen are those the nodes count, by the node that made each; a fault aimed
// at each kind of moment falls that long after it, on whom it says; one that is to leave a request possible does; what
// is no moment is refused.
#include <algorithm>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "simulator/cluster/faults.h"
#include "simulator/run.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

struct Seen {
	uint64_t t;
	Moment m;
};

// the scenarios' cluster (simulator/scenarios/suite.cpp): 3 stages of 3 shards, 22 nodes, node 21 the coordinator, shard 4's
// nodes 4 and 13; a request of 20 tokens; what comes seen
struct Run {
	std::unique_ptr<SimulatedCluster> sim;
	std::vector<Seen> seen;
	explicit Run(const std::vector<std::string> &args)
	{
		SimulateOptions o;
		o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 20;
		bool bad = false;
		CHECK(parse(o, args));
		sim = build(o, 1, &bad);
		CHECK(!bad);
		sim->moments.each = [this](const Moment &m) { seen.push_back({ sim->world.queue.now, m }); };
	}
	void until(double s) { sim->run_until(s_ns(s)); }
	std::vector<Seen> of(const std::string &name) const
	{
		std::vector<Seen> out;
		for (const Seen &s : seen)
			if (std::pair{ s.m.of, s.m.made } == *Moment::named(name))
				out.push_back(s);
		return out;
	}
	bool off(int n) const { return sim->nodes[(size_t)n].machine.power == Power::off; }
};

// worlds in which each decision is made: a shard lost with few values kept; the coordinator stopped, then going on; a
// requester cut off while another waits for its lane
const std::vector<std::string> shard_lost = { "--set", "retention_steps=2", "--fault", "kill:4,13@10" };
const std::vector<std::string> coordinator_stopped = { "--fault", "stop:c@10-20" };
const std::vector<std::string> lane_wanted = { "--requests", "2", "--every", "5", "--fault", "cut:r0@10-60" };
// ... and a request that comes once the nodes have a coordinator
const std::vector<std::string> asked_late = { "--start", "8" };

}	// namespace

TEST(moments_of_a_shard_lost)
{
	Run r(shard_lost);
	r.until(80);
	const Node::Counts c = r.sim->counts();
	CHECK(r.sim->requester_of(1)->done() && c.recomputations == 1 && c.moves == 1);
	CHECK(r.of("after-admit").size() == c.admissions && r.of("after-take-over").size() == c.take_overs &&
	      r.of("after-checkpoint").size() == c.checkpoints_completed && r.of("after-token").size() == 20 && r.of("after-done").size() == 1);
	// the node sent to shard 4 leaves its own; it says it is stuck there, the coordinator asks, and begins the attempt
	const std::vector<Seen> told = r.of("before-leave"), left = r.of("after-leave"), stuck = r.of("after-stuck");
	CHECK(told.size() == 1 && left.size() == 1 && told[0].m.node == left[0].m.node && told[0].m.shard == left[0].m.shard && left[0].m.needs == 4 &&
	      told[0].t < left[0].t);
	CHECK(!stuck.empty() && stuck[0].m.node == left[0].m.node && stuck[0].m.shard == 4);
	const std::vector<Seen> asks = r.of("before-recompute"), again = r.of("after-recompute");
	CHECK(asks.size() == 1 && again.size() == 1 && again[0].m == (Moment{ Decision::recompute, true, 21, 4, 4 }) && asks[0].m.node == 21);
	const double gap = (double)(again[0].t - asks[0].t) / 1e9;	// a poll period, as every node answers
	CHECK(gap > 0.9 && gap < 1.1, std::format("{:.3f} s from the asking to the attempt", gap));
	// every node left follows it, but the coordinator that began it no sooner than itself
	CHECK(r.of("after-follow").size() == 20 && r.of("after-follow")[0].t >= again[0].t, std::format("{} follow", r.of("after-follow").size()));
}

TEST(moments_of_two_coordinators)
{
	Run r(coordinator_stopped);
	r.until(24);
	const std::vector<Seen> lost = r.of("before-take-over"), took = r.of("after-take-over"), down = r.of("after-step-down");
	CHECK(took.size() == 2 && took[0].m.node == 21 && took[1].m.node == 20 && took[1].t > s_ns(14) && took[1].t < s_ns(20));
	CHECK(std::any_of(lost.begin(), lost.end(), [&](const Seen &s) { return s.m.node == 20 && s.t > s_ns(10) && s.t <= took[1].t; }));
	CHECK(down.size() == 1 && down[0].m.node == 20 && down[0].t > s_ns(20));
	// what the first coordinator decided the second says too: seen once
	CHECK(r.of("after-admit").size() == 1);
}

// a fault aimed at each kind of moment there is, 10 ms after it, on the node that decides or goes
TEST(faults_aimed_at_each_moment)
{
	const std::vector<std::pair<const char *, const std::vector<std::string> *>> all = {
		{ "before-admit", &asked_late }, { "after-admit", &shard_lost }, { "after-evict", &lane_wanted },
		{ "before-recompute", &shard_lost }, { "after-recompute", &shard_lost }, { "after-stuck", &shard_lost },
		{ "after-follow", &shard_lost }, { "after-watermark", &shard_lost }, { "before-checkpoint", &shard_lost },
		{ "after-checkpoint", &shard_lost }, { "after-drop", &shard_lost }, { "before-leave", &shard_lost },
		{ "after-leave", &shard_lost }, { "before-take-over", &coordinator_stopped }, { "after-take-over", &coordinator_stopped },
		{ "after-step-down", &coordinator_stopped }, { "before-done", &shard_lost }, { "after-done", &shard_lost },
		{ "after-token", &shard_lost } };
	for (const auto &[name, world] : all) {
		std::vector<std::string> args = *world;
		const int k = std::string(name) == "before-take-over" || std::string(name) == "after-token" ? 2 : 1;
		args.insert(args.end(), { "--fault", std::format("stop:self@{}#{}+0.01-0.02", name, k) });
		Run r(args);
		for (double t = 1; r.of(name).size() < (size_t)k && t < 90; t++)
			r.until(t);
		const std::vector<Seen> s = r.of(name);
		CHECK(s.size() >= (size_t)k, name);
		const Seen at = s[(size_t)k - 1];
		r.until((double)at.t / 1e9 + 0.05);
		const int self = at.m.node >= 0 ? at.m.node : r.sim->coordinators().front();
		CHECK(r.sim->stopped_at[(size_t)self] == at.t + 10000000, std::format("{}: node {} stopped at {:.3f} s, the moment at {:.3f} s", name, self,
										     (double)r.sim->stopped_at[(size_t)self] / 1e9, (double)at.t / 1e9));
		CHECK(r.sim->last_fault >= at.t + 20000000 && r.sim->faults_until >= at.t + 20000000);
	}
}

// whom a fault is of, as it falls: the others on the moment's shard; who stores what the node that left goes to; one of them
TEST(faults_aimed_at_mates_and_holders)
{
	Run r({ "--set", "retention_steps=2", "--fault", "kill:4,13@10", "--fault", "kill:mates@after-leave+0.2", "--fault", "restart:holder@after-leave+0.3-0.5" });
	r.until(30);
	const std::vector<Seen> left = r.of("after-leave");
	CHECK(!left.empty());
	const int from = left[0].m.shard;	// shard 3, nodes 3, 12 and 21, or another of block 3 - 5, which store shard 4
	for (int n = from; n < 22; n += 9)
		CHECK(r.off(n) == (n != left[0].m.node && n != 21), std::format("node {} of shard {}, left by {}", n, from, left[0].m.node));
	int restarted = 0;
	for (const SimulatedCluster::SimulatedNode &nd : r.sim->nodes) {
		restarted += nd.machine.incarnation == 2;
		CHECK(nd.machine.incarnation == 1 || nd.store.shards.count(4), std::format("node {} restarted", nd.machine.id));
	}
	CHECK(restarted == 1);
}

// Two stages of one shard, three nodes each (0, 2, 4 and 1, 3, 5), each storage its node's own shard: a request takes three
// nodes, one that stores each shard among them
TEST(faults_only_while_feasible)
{
	const auto after = [](std::vector<std::string> args) {
		args.insert(args.end(), { "--stages", "2", "--P", "1", "--replication", "3", "--spares", "0", "--store", "1" });
		auto r = std::make_unique<Run>(args);
		r->until(10.5);
		return r;
	};
	const auto count = [](const Run &r, auto is) { return std::count_if(r.sim->nodes.begin(), r.sim->nodes.end(), is); };
	const auto off = [](const auto &nd) { return nd.machine.power == Power::off; };
	const auto empty = [](const auto &nd) { return nd.store.shards.empty(); };
	for (const char *f : { "kill:~6/feasible@10", "killrand:1/feasible@10", "kill:0-5/feasible@10" }) {	// the fewest that can do
		const auto r = after({ "--fault", f });
		CHECK(count(*r, off) == 3 && r->sim->can_lose({}, SimulatedCluster::Loss::node), f);
	}
	CHECK(count(*after({ "--fault", "kill:~2@10" }), off) == 2 && count(*after({ "--fault", "kill:~6@10" }), off) == 6);
	// wiped, all of them are back: one storage of each shard is left as it was; started again, none has lost anything
	const auto wiped = after({ "--fault", "wipe:~6/feasible@10-10.2" });
	CHECK(count(*wiped, off) == 0 && count(*wiped, empty) == 4 && wiped->sim->can_lose({}, SimulatedCluster::Loss::node));
	CHECK(count(*after({ "--fault", "restart:~6/feasible@10-11" }), off) == 6);
	// one that is to come back counts, and one cut off for a while; one cut off for good does not: no other can be killed
	CHECK(count(*after({ "--fault", "restart:0,2@9-20", "--fault", "cut:4@9-20", "--fault", "kill:~6/feasible@10" }), off) >= 3);
	const auto cut = after({ "--fault", "cut:0@8", "--fault", "cut:1@8", "--fault", "cut:2@8", "--fault", "kill:~6/feasible@10" });
	CHECK(count(*cut, off) == 3 && std::all_of(cut->sim->nodes.begin(), cut->sim->nodes.begin() + 3, off), "those cut off for good are no loss");
	CHECK(count(*after({ "--fault", "kill:s1/feasible@10" }), off) == 2 && count(*after({ "--fault", "kill:s0@10" }), off) == 3);
}

// a device frozen loses what comes; one whose process is stopped takes it as it runs again
TEST(faults_a_device_frozen)
{
	Run stopped({ "--fault", "stop:4@10-14" }), frozen({ "--fault", "freeze:4@10-14" });
	for (Run *r : { &stopped, &frozen })
		r->until(13.9);
	CHECK(!stopped.sim->nodes[4].machine.held.empty() && frozen.sim->nodes[4].machine.held.empty() && !frozen.sim->running(4));
	frozen.until(80);
	CHECK(frozen.sim->running(4) && frozen.sim->requester_of(1)->done());
}

TEST(faults_that_do_not_parse)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3;
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	for (const char *f : { "kill:self@10", "kill:3@before-step-down", "kill:3@after-nothing", "kill:3@recompute", "kill:3@after-leave#0", "kill:3@after-leave#1x+1",
			       "restart:self@after-leave+1", "kill:selves@after-leave", "kill:23@after-leave", "restart:r0@1-2", "stop:3x@1-2", "kill:3", "kill:s9@10", "kill:~0@10", "freeze:3@10", "kill:3/possible@10" })
		CHECK(!schedule(sim.get(), f), f);
	for (const char *f : { "kill:self,3@after-leave", "kill:3@after-leave+1", "restart:mate@before-leave#3+0.5-1", "cut:self|holders@after-take-over#2+1-9",
			       "cut:self@after-take-over#2+1", "kill:0-3,c@7", "stop:r0@1-2", "kill:r@after-token#3", "cut:~4,r0|s2@after-token#3+0-5", "wipe:holders/feasible@before-leave+1-2" })
		CHECK(schedule(sim.get(), f), f);
}

}	// namespace simulator
