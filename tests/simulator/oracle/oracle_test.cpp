// Tests of what the oracle says of a run (simulator/oracle/oracle.h): nothing, of one in which a shard is lost and the
// request goes on of the logs, and what it counts of it; and of runs broken on purpose, each what is broken in it: a
// request that stands still, whatever happens beside it, and nothing where no request can be computed; a KV cache given
// up for another node's sake; a shard left with no node; a log its storage has lost; a token that is not the
// reference's; what is kept of a request that is over.
#include <algorithm>
#include <format>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "simulator/oracle/oracle.h"
#include "simulator/run/build.h"
#include "tests/simulator/harness.h"

using namespace protocol;

namespace simulator {

namespace {

// the scenarios' cluster (simulator/scenarios/suite.cpp): 3 stages of 3 shards, 22 nodes, shard 4's nodes 4 and 13, each
// storage the three shards of its node's stage
SimulateOptions with(std::vector<std::string> faults)
{
	SimulateOptions o;
	o.G = 3, o.P = 3, o.replication = 2, o.spares = 4, o.store = 3, o.n_gen = 40;
	o.faults = std::move(faults);
	return o;
}

// a run watched
struct Watched {
	std::unique_ptr<SimulatedCluster> sim;
	Oracle oracle;
	explicit Watched(const SimulateOptions &o) : sim(build(o, 1)), oracle(*sim, recovery_of(o, sim->env.layout, sim->env.set), rates_of(o, sim->env.layout, sim->env.set)) { sim->watcher = &oracle; }
	bool done() const { return sim->requester_of(1)->done(); }
	void until(double s, bool to_its_end = false)
	{
		sim->run_until(s_ns(s), [&] { return to_its_end && done(); });
	}
};

bool said(const std::vector<std::string> &lines, const std::string &what)
{
	return std::any_of(lines.begin(), lines.end(), [&](const std::string &s) { return s.find(what) != std::string::npos; });
}

}	// namespace

// A shard lost: the node sent to it replays its stage's log and goes on, in less than a recovery may take. The oracle
// finds nothing wrong, then or once the nodes were told of the end
TEST(oracle_finds_nothing_where_the_logs_hold_the_values)
{
	Watched w(with({ "kill:4,13@10" }));
	w.until(120);
	CHECK(w.done() && w.oracle.over(1) && w.oracle.stuck.empty() && w.oracle.untrue.empty() && w.oracle.taken_back_for_others.empty() && w.oracle.idle == 0);
	CHECK(w.oracle.nearest > 0.1 && w.oracle.nearest < 0.8, std::format("{:.2f} of the longest a recovery takes", w.oracle.nearest));
	CHECK(w.oracle.verify().problems.empty() && w.oracle.let_go().empty() && w.oracle.waiting().empty());
}

// What it counts and judges nothing by. With no fault no node begins a step its log held already, and no KV cache is
// taken back. A shard lost: the node sent to it lets its KV cache go as it leaves its own shard, the one KV cache
// taken back, and begins again the steps its stage's log holds
TEST(oracle_counts_steps_of_a_log_and_kv_caches_taken_back)
{
	Watched quiet(with({}));
	quiet.until(80, true);
	CHECK(quiet.done() && quiet.oracle.replayed == 0 && quiet.oracle.taken_back == 0);
	Watched lost(with({ "kill:4,13@10" }));
	lost.until(80, true);
	CHECK(lost.done() && lost.oracle.replayed >= 5 && lost.oracle.taken_back == 1,
	      std::format("{} steps of a log, {} KV caches taken back", lost.oracle.replayed, lost.oracle.taken_back));
}

// The longest a recovery takes, by what was lost: nothing; steps to make again, a prompt's chunks among them; weights to
// pull, of no more nodes than one gives them to
TEST(recovery_by_what_was_lost)
{
	const Recovery r{ .found_s = 24, .pull_s = 17, .pulls_most = 5, .load_s = 15, .chunk_s = 3, .token_s = 2, .stages = 3 };
	const RequestSteps steps(20, 8, 40);	// steps 0 - 2 the prompt's, to step 41
	CHECK(r.s(steps, 10, 0, 0) == 24 + 15 + 2 + 2 * 2);
	CHECK(r.s(steps, 10, 10, 0) == 24 + 15 + 3 * 3 + 8 * 2 + 2 * 2);
	CHECK(r.s(steps, 10, 0, 2) == r.s(steps, 10, 0, 0) + 34 && r.s(steps, 10, 0, 9) == r.s(steps, 10, 0, 0) + 85);
	CHECK(r.s(steps, 42, 0, 0) == r.s(steps, 41, 0, 0));	// (every step made: a token on its way)
}

// Shard 4's nodes compute nothing more from 10 s on and answer as ever: the request stands still, no fault to be found.
// It is said once, in the time a recovery takes from its last step, and no later for what happens beside it: storages
// emptied one after another, their nodes pulling and loading; a node of another shard gone for good; the requester stopped
TEST(oracle_says_a_request_stands_still_whatever_happens_beside_it)
{
	std::vector<std::string> wipes;
	for (int t = 15; t < 200; t += 15)
		wipes.push_back(std::format("wipe:5@{}-{}", t, t + 2));
	const std::vector<std::vector<std::string>> beside = { {}, wipes, { "kill:12@30", "kill:16@50" }, { "stop:r0@11-400" } };
	for (const std::vector<std::string> &faults : beside) {
		SimulateOptions o = with(faults);
		o.faults.push_back("hang:4,13@10");
		Watched w(o);
		const std::string name = faults.empty() ? "alone" : faults[0];
		w.until(11);
		const Recovery r = recovery_of(o, w.sim->env.layout, w.sim->env.set);
		// (at the most a few steps to make again, one storage to fill)
		const double by = r.s(w.sim->env.refs.at(1).steps, 12, 12, 1);
		w.until(20);
		CHECK(w.oracle.stuck.empty(), name);
		w.until(12 + by);
		CHECK(w.oracle.stuck.size() == 1 && said(w.oracle.stuck, "stands still"),
		      std::format("{}: {} said by {:.0f} s {}", name, w.oracle.stuck.size(), 12 + by, w.oracle.stuck.empty() ? "" : w.oracle.stuck[0]));
		CHECK(!w.oracle.over(1) && said(w.oracle.verify().problems, "no progress to its end") && !w.oracle.waiting().empty());
	}
}

// Of a world in which no request can be computed nothing is asked: every storage of shard 4's weights gone with its nodes;
// nor of nodes that reach some of the others alone, till the cut heals
TEST(oracle_asks_nothing_of_a_world_that_cannot)
{
	Watched gone(with({ "kill:3-5,12-14,21@10" }));
	gone.until(300);
	CHECK(gone.oracle.stuck.empty() && !gone.done());
	SimulateOptions o = with({ "hang:4,13@10", "cut:0|1@11-300" });
	Watched cut(o);
	cut.until(299);
	CHECK(cut.oracle.stuck.empty());
	cut.until(450);
	CHECK(cut.oracle.stuck.size() == 1);
}

// A log its storage lost, the node not told: said at the node's next input, whole or one step of many of it
TEST(oracle_says_a_log_lost)
{
	Watched w(with({ "forget:13@41" }));
	w.until(40);
	CHECK(w.oracle.untrue.empty() && w.sim->nodes[4].machine.node->record().log_to.parts > 20);
	FakeStorage &store = w.sim->nodes[4].store;
	std::erase_if(store.logs.at(LogId{ RequestId{ 22, 1 }, 1 }), [](const auto &v) { return v.first.step == 5; });
	store.logs_lost++;
	w.until(40.1);
	CHECK(!w.oracle.untrue.empty() && std::all_of(w.oracle.untrue.begin(), w.oracle.untrue.end(), [](const std::string &s) {
		return s.find("node 4 (shard 4, request 1) says it has") != std::string::npos && (s.find(",5) ") != std::string::npos || s.find(",5), ") != std::string::npos || s.find("(5), ") != std::string::npos);
	}), std::format("{} said", w.oracle.untrue.size()));
	w.until(41.1);
	CHECK(said(w.oracle.untrue, "node 13 (shard 4, request 1) says it has"));
}

// A KV cache of fewer steps than the one before it, in the same process, of the same request: the node's own doing as it
// went to another shard, given up for another's sake where it was
TEST(oracle_says_a_kv_cache_given_up)
{
	Watched w(with({}));
	w.until(20);
	NodeState before = w.sim->nodes[4].machine.node->state();
	w.oracle.after(4, before);
	CHECK(w.oracle.taken_back == 0);
	before.rec.cache += 2;
	before.shard = 3;
	w.oracle.after(4, before);
	CHECK(w.oracle.taken_back == 1 && w.oracle.taken_back_for_others.empty());
	before.shard = 4;
	w.oracle.after(4, before);
	CHECK(w.oracle.taken_back == 2 && said(w.oracle.verify().problems, "neither failed nor moved"));
}

// A node that left its shard of itself, and no node is on it: said, of a node that went on no other's word; and nothing
// while another is there still
TEST(oracle_says_a_shard_left_empty)
{
	Watched w(with({}));
	w.until(20);
	NodeState before = w.sim->nodes[4].machine.node->state();
	before.shard = 3;	// (nodes 3, 12 and 21 are on it)
	w.oracle.after(4, before);
	CHECK(w.oracle.emptied.empty());
	for (int n : { 3, 12, 21 })
		w.sim->power_off(n);
	w.oracle.after(4, before);
	CHECK(w.oracle.emptied.size() == 1 && said(w.oracle.verify().problems, "node 4 left shard 3"));
}

// A token at the requester, and in the nodes' storages, that is not the request's computed in one place
TEST(oracle_says_a_token_not_the_references)
{
	Watched w(with({}));
	w.until(20);
	CHECK(w.sim->requester_of(1)->tokens().out().size() > 5 && !said(w.oracle.verify().problems, "the reference's"));
	w.sim->env.refs.at(1).tokens[3]++;
	const std::vector<std::string> bad = w.oracle.verify().problems;
	CHECK(said(bad, "the requester's token 3 is") && said(bad, "node 4's token of step 5 is"));
}

// What is kept of a request that ended: a log left in a node's storage
TEST(oracle_says_a_log_kept_of_a_request_that_is_over)
{
	Watched w(with({}));
	const LogId log{ RequestId{ 22, 1 }, 1 };
	w.until(20);
	const auto kept = w.sim->nodes[4].store.logs.at(log);
	w.until(100);
	CHECK(w.done() && w.oracle.let_go().empty());
	w.sim->nodes[4].store.logs[log] = kept;
	const std::vector<std::string> bad = w.oracle.let_go();
	CHECK(bad.size() == 1 && said(bad, "node 4's storage still holds something of request 1"));
}

}	// namespace simulator
