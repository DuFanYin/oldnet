// Times the copies of weights and tables that nodes pull from each other, and the loads of weights:
// - pulled: from when a node is on a shard whose weights no node on the shard has, until it has them. Due: their bytes
//   over what the nodes that have them can give and the node can take. It asks for them as for a further copy while it
//   takes it that others are there which are gone (misses_others_on_shard_at), and only then as for a first. A second
//   node that comes to such a shard asks as the first does until it has heard of it (RecoveryRates::spread_s), and
//   shares these with it. Once another node on the shard has the weights, all of the copy belongs to `refilled`.
// - loaded: from when a node's storage has the weights of its shard until its compute side has them. Due: the read, at
//   the part of the storage's time that is left for it; and before it, in a process that has just started, that of the
//   requests in its log and of their tokens, which waits for nothing.
// - refilled: a node pulls anything else, until its storage has it all: a further copy of its shard's weights, and the
//   shards and tables that the layout assigns to it. It begins when the node has no first copy to pull, and again if it
//   gets one in between. Due: the bytes of one object after another (HostedShard::start_pull), over what the nodes that
//   have it can give and the node can take, from as many at once as its downlink takes (Link::max_providers). The time
//   in which nobody has the object does not count, nor that in which the node's log lacks something that was made:
//   it starts no range of such a copy meanwhile (Fetcher::lacks_more_urgent).
// Where links lose everything for a while, a pull or refill may take one long outage more (RecoveryRates).
// What nodes give and take follows from what else uses their links and storages (resource_shares.h).
//
// One that ends before it is done is judged only if all of it could have come by then.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "common/time.h"
#include "protocol/base/names.h"
#include "simulator/oracle/recovery_facts.h"
#include "simulator/oracle/recovery_part.h"
#include "simulator/oracle/resource_shares.h"

namespace simulator {

class CopyPace {
public:
	CopyPace(const RecoveryFacts &facts, MeasuredParts &measured)
		: facts_(facts),
		  truth_(facts.truth),
		  cluster_(facts.truth.cluster),
		  rates_(facts.rates),
		  measured_(measured)
	{
	}

	// Works out what the links and storages could carry since the last call.
	void advance();

	void on_node_arrived(int node);  // on another shard, or as a new process
	void on_node_failed(int node);   // or stopped
	void start_pull(int node, int shard);
	void on_weights_stored(int node);  // those that it pulled for its shard
	void start_load(int node, int shard, bool has_just_started);
	void on_loaded(int node);
	void update_refill(int node);  // what its storage lacks may have changed
	void stop_measuring();

	bool is_pulling() const { return !pulls_.empty(); }
	std::vector<MeasuredPart> parts_under_way() const;  // each as measured so far

private:
	// What comes as fast as the links and storages allow, beside their other work.
	struct ExpectedTransfer {
		double total = 0;             // bytes, or for a load seconds of the storage
		int objects = 1;              // one after another, each asked for when the one before has come
		double not_expected = total;  // yet
		double expected_s = 0;        // the time the others needed
		double last_ones_sum = 0;     // of each byte's ResourceShares::TakenRanges::last_ones_s

		bool is_due() const { return not_expected <= 0; }  // all of it could have come
		void advance(double arrived, double seconds, double last_ones_s = 0);
		// answer_s: from the ask for an object until some of it comes.
		double total_expected_s(double answer_s) const;
	};
	struct Pull {
		int node = protocol::no_node;
		int shard = protocol::no_shard;
		ExpectedTransfer weights;
		double took_s = 0;  // the time in which a node could provide them
		// How long its node may yet take to hear which nodes are on its shard: RecoveryRates::spread_s from its
		// start.
		double unheard_s = 0;
		// Until then it takes others that are gone for there.
		protocol::Time misses_others_at;
		// Its shard waits for this copy, as last looked at. The time only runs while that is so.
		bool is_first_copy = false;
		// False if timing was stopped while it was under way. It still takes its share of the storages.
		bool is_timed = true;
	};
	struct Load {
		int shard = protocol::no_shard;
		ExpectedTransfer read;
		double took_s = 0;
	};
	// What a node pulls besides first copies.
	struct Refill {
		uint64_t power_epoch = 0;
		// Each named by its range 0, in the order in which the node pulls them.
		std::vector<protocol::ValueName> objects;
		std::vector<protocol::ValueName> missing;  // of these, those not in its storage, as last looked at
		ExpectedTransfer copies;
		// The time in which a node could provide what it was pulling, less that in which its log lacked
		// something.
		double took_s = 0;
		bool lacked_log = false;  // as last looked at
	};
	// Their times so far.
	MeasuredPart measured_so_far(const Pull &pull) const;
	MeasuredPart measured_so_far(int node, const Load &load) const;
	MeasuredPart measured_so_far(int node, const Refill &refill) const;

	// ---- what the links and storages carry
	void advance_by(const ResourceShares &shares, double seconds);
	std::vector<double> offers_to(const ResourceShares &shares, const Pull &pull) const;
	bool is_taken_for_further(const Pull &pull) const { return pull.misses_others_at > at_; }
	void advance_load(const ResourceShares &shares, int node, Load &load, double seconds);
	void advance_refill(const ResourceShares &shares, int node, Refill &refill, double seconds);

	// ---- a pull
	bool can_provide(int node, const Pull &pull) const;
	bool is_first_copy(const Pull &pull) const { return waits_for_copy_of(truth_, pull.node); }
	bool asks_as_first_copy(const Pull &pull) const;
	const Pull *pull_of(int node) const;     // nullptr: none
	double requests_read_s(int node) const;  // with their tokens
	int count_pulls_from(int provider) const;
	// The node's pull and load are over.
	void cut_short(int node, const std::string &reason);

	// ---- a storage being refilled
	void end_refill_if_over(int node, const std::vector<protocol::ValueName> &missing, bool has_first_copy_to_pull);
	void start_refill(int node, const std::vector<protocol::ValueName> &objects);
	std::vector<protocol::ValueName> objects_to_pull(int node) const;
	double bytes_of(const protocol::ValueName &object) const;
	const protocol::ValueName &object_expected_now(const Refill &refill) const;
	bool can_provide(int provider, int taker, const protocol::ValueName &object) const;
	bool can_refill(int provider, int taker) const;
	int count_refills_from(int provider, int besides = protocol::no_node) const;  // that node's

	const RecoveryFacts &facts_;
	const GroundTruth &truth_;
	const SimulatedCluster &cluster_;
	const RecoveryRates &rates_;
	MeasuredParts &measured_;

	std::vector<Pull> pulls_;
	std::map<int, Load> loads_;      // by node
	std::map<int, Refill> refills_;  // the same
	Time advanced_until_;            // the transfers are worked out up to here
	Time at_;                        // the moment within that (advance_by)
};

}  // namespace simulator
