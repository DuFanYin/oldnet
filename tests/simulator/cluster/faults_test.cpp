// Tests of the faults of a run (simulator/cluster/faults.h): whom each spec names and when it begins and ends, what
// each kind does, faults aimed at a moment, faults that must leave a request possible, and specs that are refused.
#include <algorithm>
#include <format>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "simulator/cluster/faults.h"
#include "tests/simulator/cluster/moment_runs.h"

using namespace protocol;

namespace simulator {

namespace {

// The suite's cluster (moment_runs.h) with two requesters, endpoints 22 and 23.
std::unique_ptr<SimulatedCluster> cluster_of_two_requesters()
{
	SimulateOptions options = small_layout(16);
	options.requests = 2, options.gap_after_start_s = 1;
	return build(options, 1);
}

// The endpoints that are off after this fault has fallen, at 2 s.
std::set<int> off_after(const std::string &fault)
{
	const std::unique_ptr<SimulatedCluster> cluster = cluster_of_two_requesters();
	CHECK(schedule_fault(cluster.get(), fault + "@2"), fault);
	cluster->run_until(s_to_ns(2.1));
	std::set<int> off;
	for (int endpoint = 0; endpoint < cluster->network.endpoint_count(); endpoint++)
		if (!cluster->has_process(endpoint))
			off.insert(endpoint);
	return off;
}

// None of these is a valid fault.
void are_refused(const std::vector<std::string> &faults)
{
	const std::unique_ptr<SimulatedCluster> cluster = cluster_of_two_requesters();
	for (const std::string &fault : faults)
		CHECK(!schedule_fault(cluster.get(), fault), fault);
}

}  // namespace

// The targets: nodes, ranges of nodes, requesters, the nodes on a shard, and nodes drawn at random. Each is struck
// once.
TEST(faults_strike_whom_their_spec_names)
{
	const std::vector<std::pair<std::string, std::set<int>>> named = {
		{ "kill:3", { 3 } },
		{ "kill:0-3,21", { 0, 1, 2, 3, 21 } },
		{ "kill:7-7,7", { 7 } },
		{ "kill:s4", { 4, 13 } },
		{ "kill:s4,5", { 4, 5, 13 } },
		{ "kill:r1", { 23 } },
		{ "kill:3,r0", { 3, 22 } },
		{ "kill:r", { 22, 23 } },
	};
	for (const auto &[fault, whom] : named)
		CHECK(off_after(fault) == whom, fault);
	const std::vector<std::pair<std::string, size_t>> drawn = {
		{ "kill:~3", 3 },
		{ "kill:20,~3", 4 },
		{ "kill:~22", 22 },
		{ "kill:~100", 22 },
		{ "killrand:0.5", 11 },
		{ "killrand:0.03", 1 },
		{ "killrand:0.02", 0 },
	};
	for (const auto &[fault, nodes] : drawn) {
		const std::set<int> off = off_after(fault);
		CHECK(off.size() == nodes, std::format("{}: {} off", fault, off.size()));
		// No requester is drawn.
		CHECK(off.empty() || *off.rbegin() < 22, fault);
	}
	CHECK(off_after("kill:20,~3").contains(20));
}

// The faults of a node that last: what the node is before, during and after them.
TEST(faults_of_a_node_last_from_their_begin_to_their_end)
{
	for (const std::string kind : { "restart", "wipe", "stop", "freeze" }) {
		const std::unique_ptr<SimulatedCluster> cluster = cluster_of_two_requesters();
		CHECK(schedule_fault(cluster.get(), kind + ":4@2.25-2.5"), kind);
		CHECK(cluster->last_fault_at == s_to_ns(2.5), kind);
		const SimulatedNode &node = cluster->nodes[4];
		const std::set<int> stored = node.storage.shards;
		const bool is_wiped = kind == "wipe";
		const bool goes_off = is_wiped || kind == "restart";

		cluster->run_until(s_to_ns(2.2));
		CHECK(cluster->is_running(4), kind);
		cluster->run_until(s_to_ns(2.3));
		CHECK(!cluster->is_running(4), kind);
		CHECK(cluster->has_process(4) == !goes_off, kind);
		CHECK(node.device.is_frozen == (kind == "freeze"), kind);
		CHECK(node.storage.shards == (is_wiped ? std::set<int>{} : stored), kind);
		CHECK((goes_off ? cluster->died_at : cluster->stopped_at)[4] == s_to_ns(2.25), kind);
		cluster->run_until(s_to_ns(2.6));
		CHECK(cluster->is_running(4), kind);
		// Going off adds one, and so does starting.
		CHECK(node.device.power_epoch == (goes_off ? 3u : 1u), kind);
	}
}

// A cut separates the endpoints it names and no others, one way or both, until its end or for good.
TEST(faults_cut_separates_only_the_endpoints_it_names)
{
	const auto during = [](const std::string &fault) {
		std::unique_ptr<SimulatedCluster> cluster = cluster_of_two_requesters();
		CHECK(schedule_fault(cluster.get(), fault), fault);
		cluster->run_until(s_to_ns(2.1));
		return cluster;
	};
	const std::unique_ptr<SimulatedCluster> from_the_rest = during("cut:0-2@2-3");
	CHECK(!from_the_rest->network.can_reach(0, 5));
	CHECK(!from_the_rest->network.can_reach(5, 0));
	CHECK(from_the_rest->network.can_reach(0, 2));
	CHECK(from_the_rest->network.can_reach(5, 6));
	from_the_rest->run_until(s_to_ns(3.1));
	CHECK(from_the_rest->network.can_reach(0, 5));
	CHECK(from_the_rest->network.can_reach(5, 0));

	const std::unique_ptr<SimulatedCluster> two_sets = during("cut:0-2,r0|3-5@2-3");
	for (const int one : { 0, 2, 22 }) {
		CHECK(!two_sets->network.can_reach(one, 4));
		CHECK(!two_sets->network.can_reach(4, one));
	}
	CHECK(two_sets->network.can_reach(0, 8));
	CHECK(two_sets->network.can_reach(8, 4));

	const std::unique_ptr<SimulatedCluster> one_way = during("oneway:0-2|3-5@2-3");
	CHECK(!one_way->network.can_reach(0, 4));
	CHECK(one_way->network.can_reach(4, 0));

	const std::unique_ptr<SimulatedCluster> for_a_while = during("cut:0@2-9");
	CHECK(for_a_while->network.is_cut_off(0));
	CHECK(!for_a_while->network.is_cut_off_for_good(0));
	const std::unique_ptr<SimulatedCluster> for_good = during("cut:0@2");
	CHECK(for_good->network.is_cut_off_for_good(0));
	CHECK(!for_good->network.is_cut_off(1));
}

// "#k" means the k-th moment of its kind, and without it the first. The fault falls so long after the moment, or at
// once.
TEST(faults_fall_at_the_nth_moment_their_spec_counts)
{
	Run run({ "--fault", "kill:20@after-token", "--fault", "kill:19@after-token#3+0.5" });
	run.until(30);
	const std::vector<Seen> tokens = run.of("after-token");
	CHECK(tokens.size() > 3);
	CHECK(run.sim->died_at[20] == tokens[0].at);
	CHECK(run.sim->died_at[19] == tokens[2].at + s_to_ns(0.5));
}

// One fault for each moment that a node decides. It stops the deciding node 10 ms after the moment.
TEST(faults_fall_right_after_the_moment_they_are_aimed_at)
{
	const std::vector<std::pair<std::string, const std::vector<std::string> *>> worlds = {
		{ "after-begin", &shard_lost },
		{ "after-evict", &two_halves },
		{ "after-replay", &shard_lost },
		{ "after-leave", &shard_lost },
	};
	for (const auto &[name, world] : worlds) {
		std::vector<std::string> args = *world;
		args.insert(args.end(), { "--fault", std::format("stop:self@{}#1+0.01-0.02", name) });
		Run run(args);
		for (double until_s = 1; run.of(name).empty() && until_s < 90; until_s++)
			run.until(until_s);
		CHECK(!run.of(name).empty(), name);
		const Seen seen = run.of(name)[0];
		run.until((double)seen.at / 1e9 + 0.05);
		const int self = seen.moment.node;
		const uint64_t stopped_at = run.sim->stopped_at[(size_t)self];
		CHECK(stopped_at == seen.at + ms_to_ns(10),
			std::format("{}: node {} stopped at {} ns, not 10 ms after {} ns", name, self, stopped_at,
				seen.at));
		CHECK(run.sim->is_running(self), name);
		CHECK(run.sim->last_fault_at >= seen.at + ms_to_ns(20), name);
	}
}

// As a fault falls, the cluster tells whom it names and whom of these it strikes. Shard 4 has nodes 4 and 13, and
// endpoint 22 is the requester.
TEST(faults_tell_whom_they_name_and_whom_they_strike)
{
	Run run({ "--fault", "kill:4@2", "--fault", "kill:s4,r0@3", "--fault", "kill:~22/feasible@4", "--fault",
		"stop:s4@5-6" });
	std::vector<FallenFault> fallen;
	run.sim->on_fault = [&](const FallenFault &fault) { fallen.push_back(fault); };
	run.until(7);
	CHECK(fallen.size() == 4);
	CHECK(fallen[0].spec == "kill:4@2");
	CHECK(fallen[0].str() == "fault kill:4@2: strikes 4", fallen[0].str());
	CHECK(fallen[1].named == (std::set<int>{ 13, 22 }), fallen[1].str());
	CHECK(fallen[1].struck == fallen[1].named, fallen[1].str());
	// The 20 nodes left are all tried, and the fewest that can compute are spared.
	CHECK(fallen[2].named.size() == 20, fallen[2].str());
	CHECK(fallen[2].struck.size() == 11, fallen[2].str());
	CHECK(fallen[3].str() == "fault stop:s4@5-6: names nobody", fallen[3].str());
}

// mates: the other nodes on the shard that was left. holder: one of the nodes that store the shard moved to.
TEST(faults_aimed_at_a_leave_strike_its_shard_peers_or_a_holder)
{
	Run run({ "--fault", "kill:4,13@10", "--fault", "kill:mates@after-leave+0.2", "--fault",
		"restart:holder@after-leave+0.3-0.5" });
	run.until(30);
	const std::vector<Seen> left = run.of("after-leave");
	CHECK(!left.empty());
	const int leaver = left[0].moment.node;
	const int shard = left[0].moment.shard;  // 3 (nodes 3, 12, 21), 4 or 5: their nodes store shard 4
	for (int node = shard; node < 22; node += 9) {
		const bool is_shard_peer = node != leaver && node != 21;
		CHECK(run.is_off_node(node) == is_shard_peer,
			std::format("node {} of shard {}, left by {}", node, shard, leaver));
	}
	int restarted = 0;
	for (const SimulatedNode &node : run.sim->nodes) {
		if (node.device.incarnation == 1)
			continue;
		CHECK(node.device.incarnation == 2, node.device.name());
		CHECK(node.storage.shards.contains(4), node.device.name());
		restarted++;
	}
	CHECK(restarted == 1);
}

// Two stages of one shard, with three nodes each (0, 2, 4 and 1, 3, 5). Each storage holds the shard of its own node. A
// request needs two nodes, and among them a storage with each shard.
TEST(faults_marked_feasible_leave_enough_nodes_to_compute)
{
	const auto after = [](std::vector<std::string> args) {
		args.insert(args.end(),
			{ "--stages", "2", "--shards-per-stage", "1", "--replication", "3", "--extra-nodes", "0",
				"--shards-per-node", "1" });
		auto run = std::make_unique<Run>(args);
		run->until(10.5);
		return run;
	};
	const auto is_off = [](const SimulatedNode &node) { return node.device.power == Power::off; };
	const auto is_empty = [](const SimulatedNode &node) { return node.storage.shards.empty(); };
	const auto count = [](const Run &run, auto matches) {
		return std::count_if(run.sim->nodes.begin(), run.sim->nodes.end(), matches);
	};
	const auto off_after = [&](const std::string &fault) { return count(*after({ "--fault", fault }), is_off); };
	using Loss = SimulatedCluster::LossKind;

	// The fewest nodes that can compute a request are left.
	for (const std::string fault : { "kill:~6/feasible@10", "killrand:1/feasible@10", "kill:0-5/feasible@10" }) {
		const auto run = after({ "--fault", fault });
		CHECK(count(*run, is_off) == 4, fault);
		CHECK(run->sim->can_lose({}, Loss::node), fault);
	}
	// Without /feasible as many nodes are killed as the fault says.
	CHECK(off_after("killrand:0.5@10") == 3);
	CHECK(off_after("kill:~2@10") == 2);
	CHECK(off_after("kill:~6@10") == 6);

	// After the wipe all nodes are back, and one storage of each shard was spared. A restart loses nothing here, so
	// it spares no node.
	const auto wiped = after({ "--fault", "wipe:~6/feasible@10-10.2" });
	CHECK(count(*wiped, is_off) == 0);
	CHECK(count(*wiped, is_empty) == 4);
	CHECK(wiped->sim->can_lose({}, Loss::node));
	CHECK(off_after("restart:~6/feasible@10-11") == 6);

	// A node that will come back still counts, and so does one that is cut off for a while. A node that is cut off
	// for good does not count, so killing it costs nothing.
	const auto back_later =
		after({ "--fault", "restart:0,2@9-20", "--fault", "cut:4@9-20", "--fault", "kill:~6/feasible@10" });
	CHECK(count(*back_later, is_off) >= 3);
	const auto cut = after(
		{ "--fault", "cut:0@8", "--fault", "cut:1@8", "--fault", "cut:2@8", "--fault", "kill:~6/feasible@10" });
	CHECK(count(*cut, is_off) == 4);
	CHECK(cut->is_off_node(0) && cut->is_off_node(1) && cut->is_off_node(2), "those cut off for good are no loss");

	CHECK(off_after("kill:s1/feasible@10") == 2);
	CHECK(off_after("kill:s0@10") == 3);
}

// /feasible spares nodes according to what the fault takes. There are two stages of one shard with two nodes each, and
// every storage holds both shards. `kill` leaves as many nodes as there are shards, `wipe` leaves one storage, and
// `restart` spares none.
TEST(faults_marked_feasible_spare_nodes_by_what_the_fault_takes)
{
	const auto after = [](const std::string &fault) {
		auto run = std::make_unique<Run>(std::vector<std::string>{ "--stages", "2", "--shards-per-stage", "1",
			"--replication", "2", "--extra-nodes", "0", "--shards-per-node", "2", "--fault", fault });
		run->until(10.1);
		return run;
	};
	const auto count = [](const Run &run, auto matches) {
		return std::count_if(run.sim->nodes.begin(), run.sim->nodes.end(), matches);
	};
	const auto is_off = [](const SimulatedNode &node) { return node.device.power == Power::off; };
	const auto is_empty = [](const SimulatedNode &node) { return node.storage.shards.empty(); };
	CHECK(count(*after("kill:~4/feasible@10"), is_off) == 2);
	CHECK(count(*after("wipe:~4/feasible@10-10.2"), is_empty) == 3);
	CHECK(count(*after("restart:~4/feasible@10-10.2"), is_off) == 4);
}

// A frozen device loses what arrives. A stopped process gets it when it runs again.
TEST(faults_freeze_loses_what_arrives_and_stop_keeps_it)
{
	Run stopped({ "--fault", "stop:4@10-14" });
	Run frozen({ "--fault", "freeze:4@10-14" });
	stopped.until(13.9);
	frozen.until(13.9);
	CHECK(!stopped.sim->nodes[4].device.waiting_datagrams.empty());
	CHECK(frozen.sim->nodes[4].device.waiting_datagrams.empty());
	CHECK(!frozen.sim->is_running(4));
	frozen.until(80);
	CHECK(frozen.sim->is_running(4));
	CHECK(frozen.sim->process_of_request(1)->has_all_tokens());
}

// A read of a node's storage that fails (`unread`). There are two stages of one shard; nodes 1 and 3 are on stage 1.
// Node 3 is off from 8 s to 12 s, so its log is shorter than node 1's. It asks node 1 for what it lacks, and node 1
// reads that from its log. The first such read fails. Node 1's storage is wiped and its process restarted at
// once, as after a wipe, and it pulls its shard from node 3. The request is done all the same.
// Meanwhile node 1 fills its log from node 3. It gets the outputs of stage 0, but none of its own: it has no weights to
// make them.
// The fault falls at 11.5 s and not earlier. When node 3 stops at 8 s, a node of stage 0 that had asked it for the
// head's input asks node 1 instead, and node 1 may have to read it from its log. That read must not be the one that
// fails.
TEST(faults_unread_empties_the_storage_and_the_request_is_still_done)
{
	Run run({ "--stages", "2", "--shards-per-stage", "1", "--replication", "2", "--extra-nodes", "1",
		"--shards-per-node", "1", "--n-gen", "40", "--fault", "restart:3@8-12", "--fault", "unread:1@11.5" });
	const SimulatedCluster &cluster = *run.sim;
	const SimulatedNode &node = cluster.nodes[1];
	const auto logged = [&](int stage) {  // how many outputs of that stage its log holds
		int count = 0;
		for (const auto &[id, values] : node.storage.logs)
			for (const auto &[name, bytes] : values)
				count += name.kind == ValueKind::stage_output && name.stage_or_shard == stage;
		return count;
	};
	run.until(12);
	CHECK(cluster.wiped_storage_count == 0);
	CHECK(node.device.power_epoch == 1);
	CHECK(logged(0) > 5);
	CHECK(logged(1) > 5);

	run.until(14);
	CHECK(cluster.wiped_storage_count == 1);
	CHECK(cluster.self_emptied_storage_count == 1);
	CHECK(node.device.power_epoch == 3);
	CHECK(node.device.power == Power::running);
	CHECK(node.storage.shards.empty());
	CHECK(logged(0) > 5);
	CHECK(logged(1) == 0);

	run.until(60);
	CHECK(node.storage.shards == std::set<int>{ 1 });
	CHECK(cluster.process_of_request(1)->has_all_tokens());
	CHECK(cluster.wiped_storage_count == 1);
}

// A spec that is not valid is refused as a whole, even if a part of it is valid.
TEST(faults_refuse_a_spec_with_any_invalid_part)
{
	SimulateOptions options = small_layout(16);
	const std::unique_ptr<SimulatedCluster> cluster = build(options, 1);
	const std::vector<std::string> refused = {
		// no such kind; no target
		"kil:3@10",
		"@10",
		"kill:3",
		"kill@10",
		"kill:@10",
		// no such node, range, shard or requester; nothing to draw; one item of several that is not valid
		"kill:23@after-leave",
		"stop:3x@1-2",
		"kill:5-3@10",
		"kill:5-3,7@10",
		"kill:s9@10",
		"kill:s@10",
		"kill:r9@10",
		"kill:~0@10",
		"kill:~3x@10",
		"kill:3,x@10",
		"kill:,3@10",
		"kill:3/possible@10",
		// a name that needs a moment, without a moment; the node that decides, where none does; no such name
		"kill:self@10",
		"kill:self@after-token#3",
		"stop:self@before-begin+1-2",
		"kill:3,self@before-done",
		"cut:3|self@after-done+1-2",
		"kill:selves@after-leave",
		// no such moment, or one that has no `before`; a count that is not valid
		"kill:3@before-leave",
		"kill:3@before-take-over",
		"kill:3@after-nothing",
		"kill:3@after",
		"kill:3@after-leave#0",
		"kill:3@after-leave#1x+1",
		"kill:3@after-leave#",
		"kill:3@after-leave#x",
		// a time that is not valid; a fault that lasts, without an end or with one before its beginning
		"kill:3@",
		"kill:3@x",
		"kill:3@after-leave+",
		"restart:self@after-leave+1",
		"restart:3@3-3",
		"wipe:3@3-2",
		"wipe:3@10",
		"stop:3@10",
		"freeze:3@10",
		// a cut with one side empty or missing
		"oneway:3@10",
		"cut:3|@10",
		"cut:|3@10",
		// faults that a requester cannot have
		"restart:r0@1-2",
		"wipe:3,r0@1-2",
		"freeze:r0@1-2",
		"unread:r0@10",
		"hang:r0@10",
		"corrupt:r@10",
		"forget:r0@10",
	};
	for (const std::string &fault : refused)
		CHECK(!schedule_fault(cluster.get(), fault), fault);
	const std::vector<std::string> taken = {
		"kill:self,3@after-leave",
		"kill:3@after-leave+1",
		"restart:mate@after-leave#3+0.5-1",
		"cut:self|holders@after-replay#2+1-9",
		"cut:self@after-replay#2+1",
		"kill:0-3,21@7",
		"stop:r0@1-2",
		"kill:r@after-token#3",
		"cut:~4,r0|s2@after-token#3+0-5",
		"wipe:holders/feasible@after-leave+1-2",
		"unread:4@10",
		"unread:s2/feasible@after-replay+0.1",
		"hang:s2@after-token#3",
	};
	for (const std::string &fault : taken)
		CHECK(schedule_fault(cluster.get(), fault), fault);
}

// Refused: an end that is not later than the beginning.
TEST(faults_refuse_an_end_not_after_the_begin)
{
	are_refused({ "cut:3@5-2", "cut:3@5-5", "oneway:3|4@5-2", "cut:3@after-leave+5-2", "stop:3@5-2" });
}

// Refused: a time with anything after it.
TEST(faults_refuse_text_after_a_time)
{
	are_refused(
		{ "kill:3@2junk", "kill:3@2-", "kill:3@after-leave+1x", "stop:3@2-3junk", "stop:3@2-3-4", "cut:3@2-" });
}

// Refused: a negative number of a requester.
TEST(faults_refuse_a_negative_requester) { are_refused({ "kill:r-1@2", "stop:r-1@2-3", "cut:r-2@2-3" }); }

// Refused: a share that is not a number.
TEST(faults_refuse_a_share_that_is_not_a_number)
{
	are_refused({ "killrand:abc@2", "killrand:@2", "killrand@2", "killrand:0.5x@2", "killrand:x/feasible@2" });
}

// Refused: a share below 0 or above 1. Both 0 and 1 are valid.
TEST(faults_refuse_a_share_outside_0_to_1)
{
	are_refused({ "killrand:1.5@2", "killrand:-0.5@2", "killrand:22@2", "killrand:2/feasible@2" });
	const std::unique_ptr<SimulatedCluster> cluster = cluster_of_two_requesters();
	CHECK(schedule_fault(cluster.get(), "killrand:0@2"));
	CHECK(schedule_fault(cluster.get(), "killrand:1@2"));
}

// Refused: a number after a space or a sign, and nan and inf.
TEST(faults_refuse_a_number_after_a_space_or_a_sign)
{
	are_refused({ "kill: 3@2", "kill:+3@2", "kill:0- 3@2", "kill:~ 3@2", "kill:s+4@2", "kill:3@ 2", "kill:3@+2",
		"stop:3@2- 3", "kill:3@after-leave#+1", "kill:3@nan", "kill:3@inf", "stop:3@2-inf" });
}

// Refused: an empty item in a set.
TEST(faults_refuse_an_empty_item_in_a_set)
{
	are_refused({ "kill:3,@10", "kill:3,,4@10", "kill:self,@after-leave", "cut:3,|4@2-3", "cut:3|4,@2-3" });
}

// Refused: a negative time.
TEST(faults_refuse_a_negative_time)
{
	are_refused({ "kill:3@-1", "stop:3@-1-2", "cut:3@-2--1", "kill:3@after-leave+-1", "stop:3@after-leave+-1-2" });
}

// Refused: two ~K in one set. Each side of a cut may have one.
TEST(faults_refuse_two_drawn_items_in_one_set)
{
	are_refused({ "kill:~2,~3@2", "cut:~2,~3@2-3", "cut:4|~2,5,~3@2-3" });
	CHECK(schedule_fault(cluster_of_two_requesters().get(), "cut:~2,r0|~3@2-3"));
}

// A time may have an exponent. The dash in it does not separate two times.
TEST(faults_accept_a_time_with_an_exponent)
{
	const std::unique_ptr<SimulatedCluster> cluster = cluster_of_two_requesters();
	CHECK(schedule_fault(cluster.get(), "stop:4@5e-1-2.5e0"));
	CHECK(cluster->last_fault_at == s_to_ns(2.5));
	cluster->run_until(s_to_ns(1));
	CHECK(cluster->stopped_at[4] == s_to_ns(0.5));
}

// Refused: an end for a fault that has none.
TEST(faults_refuse_an_end_for_a_kind_that_has_none)
{
	for (const std::string kind : { "kill:3", "killrand:0.5", "corrupt:3", "hang:3", "forget:3", "unread:3" }) {
		are_refused({ kind + "@2-5", kind + "@after-leave+2-5" });
		CHECK(schedule_fault(cluster_of_two_requesters().get(), kind + "@2"), kind);
	}
}

// The nodes start one by one within 100 ms. A node that is off by then does not start by itself. If it was killed it
// never starts; if it is restarted it starts once, at that time.
TEST(faults_that_power_off_a_node_before_its_start_keep_it_off)
{
	const std::unique_ptr<SimulatedCluster> killed = cluster_of_two_requesters();
	CHECK(schedule_fault(killed.get(), "kill:0-21@0"));
	killed->run_until(s_to_ns(0.2));
	for (const SimulatedNode &node : killed->nodes) {
		CHECK(!killed->has_process(node.device.id), node.device.name());
		CHECK(node.device.incarnation == 0, node.device.name());
	}

	for (const std::string fault : { "restart:0-21@0-0.05", "wipe:0-21@0-0.05" }) {
		const std::unique_ptr<SimulatedCluster> cluster = cluster_of_two_requesters();
		CHECK(schedule_fault(cluster.get(), fault), fault);
		cluster->run_until(s_to_ns(0.2));
		for (const SimulatedNode &node : cluster->nodes) {
			CHECK(cluster->is_running(node.device.id), fault + " " + node.device.name());
			CHECK(node.device.booted_at == s_to_ns(0.05), fault + " " + node.device.name());
			// Going off adds one, and so does starting.
			CHECK(node.device.power_epoch == 2, fault + " " + node.device.name());
		}
	}
}

// A node that is stopped before it has started starts when it resumes.
TEST(faults_that_stop_a_node_before_its_start_delay_it_to_the_resume)
{
	for (const std::string fault : { "stop:0-21@0-0.15", "freeze:0-21@0-0.15" }) {
		const std::unique_ptr<SimulatedCluster> cluster = cluster_of_two_requesters();
		CHECK(schedule_fault(cluster.get(), fault), fault);
		cluster->run_until(s_to_ns(0.14));
		for (const SimulatedNode &node : cluster->nodes)
			CHECK(node.device.incarnation == 0, fault + " " + node.device.name());
		cluster->run_until(s_to_ns(0.2));
		for (const SimulatedNode &node : cluster->nodes) {
			CHECK(cluster->is_running(node.device.id), fault + " " + node.device.name());
			CHECK(node.device.booted_at == s_to_ns(0.15), fault + " " + node.device.name());
			CHECK(node.device.power_epoch == 1, fault + " " + node.device.name());
		}
	}
}

// A node that has not started yet is on no shard, so a fault of a shard does not strike it.
TEST(faults_of_a_shard_do_not_strike_nodes_not_yet_started)
{
	const std::unique_ptr<SimulatedCluster> cluster = cluster_of_two_requesters();
	CHECK(schedule_fault(cluster.get(), "kill:s4@0"));
	CHECK(schedule_fault(cluster.get(), "kill:s0,s8@0.1"));
	cluster->run_until(s_to_ns(0.2));
	for (int node = 0; node < 22; node++) {
		const int shard = cluster->env.layout.home_shard(node);
		const bool is_killed = shard == 0 || shard == 8;
		CHECK(cluster->has_process(node) == !is_killed, std::format("node {} of shard {}", node, shard));
	}
}

}  // namespace simulator
