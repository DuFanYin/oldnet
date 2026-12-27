// Tests of how fast a recovery goes (simulator/oracle/pace.h), on the scenarios' cluster: 3 stages of 3 shards, 22 nodes,
// each storage the three shards of its node's stage; node 21 leads.
#include <algorithm>
#include <cmath>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "protocol/serving/log.h"
#include "simulator/oracle/oracle.h"
#include "simulator/run/build.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

struct Paced {
	std::unique_ptr<SimulatedCluster> sim;
	Oracle oracle;
	// faster: links and storages taken to be so many times as fast; steps: ... a step
	Paced(const SimulateOptions &o, double faster = 1, double seconds = 150, double steps = 1)
		: sim(build(o, o.seed)), oracle(*sim, recovery_of(o, sim->env.layout, sim->env.set), rates(o, faster, steps))
	{
		sim->watcher = &oracle;
		sim->run_until(s_ns(seconds), [&] {
			for (int k = 1; k <= o.requests; k++)
				if (!sim->requester_of((uint32_t)k)->done())
					return false;
			return true;
		});
		oracle.pace.end();
	}
	Rates rates(const SimulateOptions &o, double faster, double steps) const
	{
		Rates r = rates_of(o, sim->env.layout, sim->env.set);
		r.up *= faster;
		r.down *= faster;
		for (Rates::Storage &s : r.storages)
			s.rate *= faster;
		for (Rates::Step *s : { &r.token, &r.chunk }) {
			s->ask_s /= steps;
			for (double &of : s->head_s)
				of /= steps;
			for (Rates::Step::Stage &g : s->stages) {
				for (double &of : g.compute_s)
					of /= steps;
				for (double *of : { &g.wait_s, &g.log_s, &g.up_s })
					*of /= steps;
			}
		}
		return r;
	}
	std::vector<Pace::Took> of(Part p) const
	{
		std::vector<Pace::Took> out;
		std::copy_if(oracle.pace.took.begin(), oracle.pace.took.end(), std::back_inserter(out), [&](const Pace::Took &t) { return t.part == p; });
		return out;
	}
	std::string str() const
	{
		std::string s;
		for (const Pace::Took &t : oracle.pace.took)
			s += std::format("{} node {} shard {}: {:.2f} s of {:.2f}; ", name_of(t.part), t.node, t.shard, t.took_s, t.due_s);
		return s;
	}
};

SimulateOptions with(std::vector<std::string> faults)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 40;
	o.device.storage.mbs = 20;
	o.faults = std::move(faults);
	return o;
}

}	// namespace

// Shard 4's nodes gone, and all but one of each other shard's of its stage: a node of another stage comes, and pulls the
// weights of the two left that hold them (12 and 14): 32.7 MB at 5 MB/s. Each part is timed once; with links and storages
// said to be ten times as fast, the pull is the one slow
TEST(pace_times_each_part_of_a_recovery)
{
	const SimulateOptions o = with({ "kill:3-5,13,21@10" });
	const Paced p(o);
	for (Part part : { Part::found, Part::pulled, Part::loaded, Part::caught_up, Part::stepped, Part::core_walk, Part::core_recovery })
		CHECK(p.of(part).size() == 1, std::format("{}: {}", name_of(part), p.str()));
	CHECK(p.oracle.pace.slow().empty(), p.str());
	const std::vector<Pace::Took> pulled = p.of(Part::pulled), found = p.of(Part::found);
	CHECK(pulled.size() == 1 && pulled[0].shard == 4 && pulled[0].due_s > 6 && pulled[0].due_s < 7 && found[0].node == pulled[0].node, p.str());
	// (the timeout, twice what 22 nodes take to be told: 3.94 meetings of 0.25 s and a trip one after another; and an
	// ask's answer)
	const double answer_s = rates_of(o, p.sim->env.layout, p.sim->env.set).answer_s;
	CHECK(found.size() == 1 && std::abs(found[0].due_s - (4 + 2 * 3.942 * 0.274 + answer_s)) < 0.01 && found[0].times() < 1, p.str());
	// ... from when a node ran again, which may be the one to come: two seconds later
	const Paced back(with({ "kill:3-5,13,21@10", "restart:0@10-12" }));
	const std::vector<Pace::Took> later = back.of(Part::found);
	CHECK(later.size() == 1 && std::abs(later[0].due_s - found[0].due_s - 2) < 0.1 && later[0].times() < 1, back.str());
	const Paced fast(o, 10);
	const std::vector<std::string> slow = fast.oracle.pace.slow();
	CHECK(slow.size() == 1 && slow[0].find("on shard 4, pulled its weights in") != std::string::npos, slow.empty() ? fast.str() : slow[0]);
	CHECK(!fast.oracle.verify().problems.empty());
}

// A shard's six nodes gone, and one comes: alone, it gives its parts of a step to five times the nodes it does where
// every shard has as many, and the step is to take that much of its stage's link longer
TEST(pace_of_a_step_a_node_gives_alone)
{
	SimulateOptions o;
	o.G = 2, o.P = 2, o.replication = 5, o.spares = 2, o.store = 3, o.n_gen = 40;
	o.faults = { "kill:1,5,9,13,17,21@10" };
	const Paced p(o);
	const Rates r = rates_of(o, p.sim->env.layout, p.sim->env.set);
	const std::vector<int> nominal = { 0, 0 };
	const double due = r.token.through_s(nominal) + 4 * r.token.stages[0].up_s + protocol::steps_unwritten_most * r.token.stages[r.token.slowest(nominal)].log_s;
	const std::vector<Pace::Took> stepped = p.of(Part::stepped);
	CHECK(r.token.stages[0].up_s > 0.03 && stepped.size() == 1 && std::abs(stepped[0].due_s - due) < 1e-9, std::format("{:.4f}: {}", due, p.str()));
	CHECK(p.oracle.pace.slow().empty(), p.str());
}

// With no failure the request walks from its first token to its last, a step in the time one is to take; a node lost that
// leaves its shard another cuts the walk in two, what the others wait to miss it in neither. No recovery to time
TEST(pace_of_the_steps_with_no_shard_lost)
{
	const Paced quiet(with({}));
	const std::vector<Pace::Took> walked = quiet.of(Part::walked);
	CHECK(walked.size() == 1 && walked[0].times() > 0.9 && walked[0].times() < 1.1, quiet.str());
	CHECK(quiet.oracle.pace.took.size() == 2 && quiet.of(Part::core_walk).size() == 1 && quiet.of(Part::core_walk)[0].times() < 0.1, quiet.str());
	const Paced p(with({ "kill:4@15" }));
	CHECK(p.of(Part::walked).size() == 2 && p.of(Part::walked)[1].times() < 1.1 && p.of(Part::found).empty() && p.of(Part::loaded).empty(), p.str());
}

// A slow node beside another of its shard holds nobody up: the other's values are there first. With both of a shard slow,
// its stage computes three times as long, and so do their rows of the head; the other stages take the time they did
TEST(pace_of_the_steps_with_slow_nodes)
{
	const Paced quiet(with({}));
	const std::vector<int> nominal = { 0, 0, 0 };	// (the slow kind: 1)
	for (const auto &[slow, by_stage] : { std::pair(std::vector<int>{ 4 }, nominal), std::pair(std::vector<int>{ 4, 13 }, std::vector<int>{ 0, 1, 0 }) }) {
		SimulateOptions o = with({});
		o.slow = slow;
		const Paced p(o);
		const Rates r = rates_of(o, p.sim->env.layout, p.sim->env.set);
		const std::vector<Pace::Took> was = quiet.of(Part::walked), walked = p.of(Part::walked);
		CHECK(was.size() == 1 && walked.size() == 1, p.str());
		const double longer = walked[0].due_s - was[0].due_s, a_step = r.token.through_s(by_stage) - r.token.through_s(nominal);
		CHECK(std::abs(longer - 38 * a_step) < 1e-6 && walked[0].times() > 0.9 && walked[0].times() < 1.1, std::format("{:.4f} s a step: {}{}", a_step, quiet.str(), p.str()));
	}
}

// Each node by its own device: shard 4's nodes gone, the one that comes in their stead (17) has a storage half as fast as the
// others', and is to load its shard in twice the time, whichever kind the other nodes are of
TEST(pace_of_a_load_from_a_storage_of_another_kind)
{
	const SimulateOptions o = with({ "kill:4,13@10" });
	const Paced alike(o);
	const std::vector<Pace::Took> was = alike.of(Part::loaded);
	CHECK(was.size() == 1, alike.str());
	for (const bool its_own : { true, false }) {
		SimulateOptions x = o;
		std::string nodes;	// that node; or every other
		for (int n = 0; n < 22; n++)
			if ((n == was[0].node) == its_own)
				nodes += std::format("{}{}", nodes.empty() ? "" : ",", n);
		x.kinds = { "old:" + nodes + ":storage-mbs=10,storage-ms=1" };
		const Paced p(x);
		const std::vector<Pace::Took> loaded = p.of(Part::loaded);
		CHECK(loaded.size() == 1 && loaded[0].node == was[0].node && std::abs(loaded[0].due_s / was[0].due_s - (its_own ? 2 : 1)) < 0.01 && loaded[0].times() < 1.1, p.str());
	}
}

// A memory half as fast has a step wait twice as long for its weights' read, and no more: what its ops take beyond that,
// and each token more, are as they were; the plan's conditions and the oracle's rates go by the same
TEST(pace_of_a_slower_memory_alone)
{
	SimulateOptions o = with({});
	o.config.model.stage_ms = { 200, 200, 200 };
	o.config.model.stage_ops_ms = { 60, 60, 60 };
	const auto on = [&](const char *kind) {
		SimulateOptions x = o;
		if (*kind)
			x.kinds = { kind };
		return x;
	};
	const SimulateOptions slow = on("old:0-21:mem-gbs=0.25");
	const Paced nominal(on("")), p(slow);
	const Rates r = rates_of(slow, p.sim->env.layout, p.sim->env.set);
	const auto near = [](double a, double b) { return std::abs(a - b) < 1e-6; };
	CHECK(near(r.token.stages[0].compute_s[0], 0.26) && near(r.token.stages[0].compute_s[1], 0.46) && near(r.token.head_s[1], 2 * r.token.head_s[0]));
	CHECK(near(r.chunk.stages[0].compute_s[1] - r.chunk.stages[0].compute_s[0], 0.2));
	const auto step_s = [&](const SimulateOptions &x) { return conditions_of(x, p.sim->env.layout, p.sim->env.set).step_s; };
	CHECK(near(step_s(slow) - step_s(on("")), 0.2));
	const std::vector<Pace::Took> was = nominal.of(Part::walked), walked = p.of(Part::walked);
	CHECK(was.size() == 1 && walked.size() == 1, p.str());
	CHECK(near(walked[0].due_s - was[0].due_s, 38 * (3 * 0.2 + 0.012)) && std::abs(walked[0].times() - was[0].times()) < 0.05, nominal.str() + p.str());
}

// A node whose storage was emptied takes the weights of its shards in beside the request, which goes on with the shard's
// other node: its core's work of that is a recovery's, not the request's. Its three shards come of the others of its
// stage that hold them, at what their links up have left beside the request; with links and storages said to be three
// times as fast, it is slow
TEST(pace_of_a_storage_filled_beside_a_request)
{
	const SimulateOptions o = with({ "wipe:4@10-11" });
	const Paced p(o, 1, 300);
	const std::vector<Pace::Took> walk = p.of(Part::core_walk), recovery = p.of(Part::core_recovery), refilled = p.of(Part::refilled);
	CHECK(walk.size() == 1 && walk[0].node != 4 && walk[0].times() < 0.06, p.str());
	CHECK(recovery.size() == 1 && recovery[0].node == 4 && recovery[0].times() > walk[0].times(), p.str());
	const Rates r = rates_of(o, p.sim->env.layout, p.sim->env.set);
	const double least = 3 * r.shard_bytes / std::min(r.down, r.storages[0].rate);	// (its link down full all along)
	CHECK(refilled.size() == 1 && refilled[0].node == 4 && refilled[0].due_s > least && refilled[0].times() > 0.5 && refilled[0].times() < Pace::most[(size_t)Part::refilled],
	      std::format("{:.2f}: {}", least, p.str()));
	CHECK(p.oracle.pace.slow().empty(), p.str());
	const Paced fast(o, 3, 300);
	const std::vector<std::string> slow = fast.oracle.pace.slow();
	CHECK(std::any_of(slow.begin(), slow.end(), [](const std::string &s) { return s.find("node 4") != std::string::npos && s.find("(refilled)") != std::string::npos; }),
	      fast.str());
}

// ... and is killed two seconds on, or stopped for longer than the weights take: what its storage lacks is no one's to
// wait for meanwhile, and nothing is said of it, however long the request goes on. The one stopped is timed anew as it
// goes on, of what it lacks then
TEST(pace_of_a_storage_filled_no_more_once_its_node_fails_or_is_stopped)
{
	const auto said = [](const Paced &p) {
		std::string all = p.str();
		for (const std::string &s : p.oracle.pace.slow())
			all += s + "; ";
		return all;
	};
	const Paced killed(with({ "wipe:4@10-11", "kill:4@13" }), 1, 300);
	CHECK(killed.of(Part::refilled).empty() && killed.oracle.pace.slow().empty(), said(killed));
	SimulateOptions o = with({ "wipe:4@10-11", "stop:4@13-43" });
	o.n_gen = 80;
	const Paced stopped(o, 1, 300);
	const std::vector<Pace::Took> refilled = stopped.of(Part::refilled);
	CHECK(refilled.size() == 1 && refilled[0].node == 4 && refilled[0].took_s < 30 && stopped.oracle.pace.slow().empty(), said(stopped));
}

// ... with storages of 0.2 MB/s, a piece of a copy takes 2.4 s of one, more than a step takes, and two steps' logs are
// written after one; where every storage that has the tables gives copies, each step's rows wait for one
TEST(pace_of_the_steps_as_a_slow_storage_is_filled)
{
	for (const auto &[faults, a_piece] : { std::pair(std::vector<std::string>{ "wipe:4@10-11" }, steps_unwritten_most),
					       std::pair(std::vector<std::string>{ "kill:0,2,9,11,18-20@4", "wipe:10@4-5" }, 1) }) {
		SimulateOptions o = with(faults);
		o.device.storage.mbs = 0.2144;
		const Paced p(o, 1, 600);
		const Rates r = rates_of(o, p.sim->env.layout, p.sim->env.set);
		const std::vector<Pace::Took> walked = p.of(Part::walked);
		const double due = r.piece_s / a_piece + r.token.log_most_s();	// a step's, once the storage takes the copies in
		const double step_s = r.token.through_s({ 0, 0, 0 });
		CHECK(due > step_s && !walked.empty(), std::format("{:.2f} {:.2f}: {}", due, step_s, p.str()));
		CHECK(!walked.empty() && walked.back().due_s > 25 * due && walked.back().times() > 0.6 && walked.back().times() < 1.15, p.str());
	}
}

// Two requests, a node of each shard of the last stage left, and of those two one goes to the other shard and its
// storage is emptied: as the first request ends, the second goes on with no log of the last stage at that shard, which
// makes the second's steps again. That is a catching up, a step of the stage's each, not a walk (it takes less than
// that: the sums of those steps are held by the nodes ahead, and are taken of them at once); and one that took five
// times what it was to is slow all the same
TEST(pace_of_a_stage_that_makes_its_steps_again)
{
	SimulateOptions o;
	o.G = 2, o.P = 2, o.replication = 5, o.spares = 2, o.store = 3, o.n_gen = 24, o.requests = 2, o.every = 3.03412, o.seed = 6007;
	o.net.jitter_ms = 2, o.config.model.cb_ms = 3.69371, o.config.bugs.forgotten_answer = 0.313759;
	o.faults = { "cut:~11,r1@before-begin+0.001-24.088", "wipe:self/feasible@after-evict#1+0.372-0.594", "killrand:0.927/feasible@after-token#34+0.555" };
	const Paced p(o, 1, 150);
	const std::vector<Pace::Took> caught = p.of(Part::caught_up);
	const auto second = std::find_if(caught.begin(), caught.end(), [](const Pace::Took &t) { return t.request == 2; });
	CHECK(p.sim->requester_of(2)->done() && second != caught.end() && second->took_s > 5 && second->times() > 0.5 && second->times() < 1.5, p.str());
	CHECK(p.oracle.pace.slow().empty(), p.str());
	const Paced fast(o, 1, 150, 5);
	const std::vector<std::string> slow = fast.oracle.pace.slow();
	CHECK(std::any_of(slow.begin(), slow.end(), [](const std::string &s) { return s.find("request 2: ") != std::string::npos && s.find("(caught-up)") != std::string::npos; }),
	      fast.str());
}

// A pull under way while nothing is to be asked is not timed, and reads of the storages still: a node that loads its
// shard after, one of the two that pull is given by, has that much longer for it. (Node 20's two on shard 2 are killed
// two seconds before the others: killed with them, it may take shard 1's as gone before its own and leave shard 2 for
// shard 1, by which of them it happened to hear last)
TEST(pace_of_a_load_beside_a_pull_not_timed)
{
	SimulateOptions o = with({ "kill:2,11@8", "kill:0-1,9-10,19@10", "cut:3|4@16-18", "restart:20@19-19.5" });
	o.device.storage.mbs = 1;
	const Paced p(o);
	const std::vector<Pace::Took> loaded = p.of(Part::loaded);
	const auto it = std::find_if(loaded.begin(), loaded.end(), [](const Pace::Took &t) { return t.node == 20; });
	CHECK(p.of(Part::pulled).empty() && it != loaded.end(), p.str());
	CHECK(it != loaded.end() && it->took_s > 35 && it->times() > 0.7 && it->times() < 1.2, p.str());
}

// Nodes that do not all reach each other are asked nothing; nor is one that was stopped and goes on
TEST(pace_asks_nothing_of_a_cut_or_of_one_that_goes_on)
{
	const Paced cut(with({ "kill:4,13@10", "cut:0|1@9-140" }));
	CHECK(cut.of(Part::found).empty() && cut.of(Part::loaded).empty() && cut.of(Part::stepped).empty(), cut.str());
	const Paced stopped(with({ "stop:4,13@10-13" }));
	CHECK(stopped.of(Part::found).empty() && stopped.of(Part::loaded).empty(), stopped.str());
}

}	// namespace simulator
