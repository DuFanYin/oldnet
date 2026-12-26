// Tests of the faults aimed at moments (simulator/cluster/faults.h): a fault aimed at each kind of moment falls that long
// after it, on whom it says; one that is to leave a request possible does; what is no moment is refused.
#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include "simulator/cluster/faults.h"
#include "tests/simulator/cluster/moment_runs.h"

using namespace protocol;

namespace simulator {

// a fault aimed at each kind of moment a run comes to, 10 ms after it, on the node that decides or goes. (No run comes
// to a node stuck, a recomputation or a node following one: what a node takes is in the logs)
TEST(faults_aimed_at_each_moment)
{
	const std::vector<std::pair<const char *, const std::vector<std::string> *>> all = {
		{ "before-admit", &asked_late }, { "after-admit", &shard_lost }, { "after-evict", &lane_wanted },
		{ "after-watermark", &shard_lost }, { "before-checkpoint", &shard_lost },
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
	for (const SimulatedNode &nd : r.sim->nodes) {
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

// A read of a node's storage that fails (unread). Two stages of one shard, two nodes each (0, 4 and 1, 3), a step's
// values kept in memory: node 3, of stage 1, starts again at 12 s, its log shorter than node 1's, and asks node 1 for
// what the steps past it take, which node 1 reads of its log for it. Node 1's first read fails: its storage is
// emptied and its process started again at once, as after a wipe, and it pulls its shard of node 3; the request is
// done all the same. Its log is filled of node 3's meanwhile: of what it made itself it holds none, with no weights to
// make it. Until a log is read for another nothing comes of the fault
TEST(faults_a_read_that_fails)
{
	Run r({ "--stages", "2", "--P", "1", "--replication", "2", "--spares", "1", "--store", "1", "--load-ms", "200", "--n-gen", "40", "--set", "retention_steps=1",
		"--set", "checkpoint_every=0", "--fault", "restart:3@8-12", "--fault", "unread:1@8" });
	const SimulatedNode &node = r.sim->nodes[1];
	const auto logged = [&](int stage) {	// the values its log holds that this stage hands on
		int n = 0;
		for (const auto &[id, values] : node.store.logs)
			n += (int)std::count_if(values.begin(), values.end(), [&](const auto &v) { return v.first.kind == Kind::handed && v.first.at == stage; });
		return n;
	};
	r.until(12);
	CHECK(r.sim->storages_wiped == 0 && node.machine.life == 1 && logged(0) > 5 && logged(1) > 5);
	r.until(14);
	CHECK(r.sim->storages_wiped == 1 && r.sim->storages_emptied == 1 && r.sim->last_wipe > s_ns(12) && r.sim->last_fault >= r.sim->last_wipe);
	CHECK(node.machine.life == 3 && node.machine.power == Power::up && node.store.shards.empty() && logged(0) > 5 && logged(1) == 0);
	r.until(60);
	CHECK(node.store.shards == std::set<int>{ 1 } && r.sim->requester_of(1)->done() && r.sim->storages_wiped == 1);
}

TEST(faults_that_do_not_parse)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3;
	const std::unique_ptr<SimulatedCluster> sim = build(o, 1);
	for (const char *f : { "kill:self@10", "kill:3@before-step-down", "kill:3@after-nothing", "kill:3@recompute", "kill:3@after-leave#0", "kill:3@after-leave#1x+1",
			       "restart:self@after-leave+1", "kill:selves@after-leave", "kill:23@after-leave", "restart:r0@1-2", "stop:3x@1-2", "kill:3", "kill:s9@10", "kill:~0@10", "freeze:3@10", "kill:3/possible@10", "unread:r0@10" })
		CHECK(!schedule(sim.get(), f), f);
	for (const char *f : { "kill:self,3@after-leave", "kill:3@after-leave+1", "restart:mate@before-leave#3+0.5-1", "cut:self|holders@after-take-over#2+1-9",
			       "cut:self@after-take-over#2+1", "kill:0-3,c@7", "stop:r0@1-2", "kill:r@after-token#3", "cut:~4,r0|s2@after-token#3+0-5", "wipe:holders/feasible@before-leave+1-2", "unread:4@10", "unread:s2/feasible@after-recompute+0.1" })
		CHECK(schedule(sim.get(), f), f);
}

}	// namespace simulator
