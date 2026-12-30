// Times the copies of weights and tables that nodes pull from each other:
// - pulled: from when a node is on a shard whose weights no node on the shard has, until it has them. Due: their bytes
//   over what the nodes that have them can send: each one's uplink, less what it sends ahead of weights, and its
//   storage's reads, shared among the nodes that pull from it, and no more than the few ranges that it holds for others
//   at a time (ReadsForPeers). The puller's downlink and storage are a limit too. A second node that comes to such a
//   shard asks as the first does until it has heard of it (RecoveryRates::spread_s), and shares these with it. Once
//   another node on the shard has the weights, all of the copy belongs to `refilled`.
// - refilled: a node pulls anything else, until its storage has it all: a further copy of its shard's weights, and the
//   shards and tables that the layout assigns to it. It begins when the node has no first copy to pull, and again if it
//   gets one in between. Due: the bytes of one object after another (HostedShard::start_pull), over what the nodes that
//   have it can send once they have no first copy to provide, from as many at once as the puller's downlink takes
//   (Link::max_providers). The puller's downlink and storage are a limit too. The time in which nobody has the object
//   does not count. The time in which the node catches up on a request counts in what this took, not in what is due.
//   The time in which values of a request are under way to a node with no weights loaded counts in neither: it
//   fetches them in the background and starts no range of such a copy meanwhile (find_weights_to_fetch). A value
//   comes from one node, so its bytes are under way for as long as one uplink takes to send them, at least.
//
// One that ends before it is done is measured only if all of it could have come by then.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "common/time.h"
#include "protocol/base/names.h"
#include "simulator/oracle/recovery_facts.h"
#include "simulator/oracle/recovery_part.h"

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

	void on_sent_ahead_of_weights(int from, size_t bytes);  // everything a node sends except weights and tables
	void on_value_sent_to(int to, size_t bytes);            // of those, the pieces of values
	// Works out what the links and storages could carry since the last call.
	void advance();

	void on_node_arrived(int node);  // on another shard, or as a new process
	void on_node_failed(int node);   // or stopped
	void start_pull(int node, int shard);
	void on_weights_stored(int node);  // those that it pulled for its shard
	void update_refill(int node);      // what its storage lacks may have changed
	void stop_measuring();

	bool is_pulling() const { return !pulls_.empty(); }
	// The storage's time that the node gave to others while it loaded its shard, since it came to the shard or
	// stored its weights.
	double storage_lent_s(int node) const;
	std::vector<std::string> find_slow_parts() const;  // of those under way

private:
	// Bytes that come as fast as the links and storages allow, beside the other transfers.
	struct ExpectedTransfer {
		double total_bytes = 0;
		double bytes_not_expected = 0;  // yet
		double expected_s = 0;          // the time the others needed

		bool is_due() const { return bytes_not_expected <= 0; }  // all of it could have come
		void advance(double arrived_bytes, double seconds);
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
		// Its shard waits for this copy, as last looked at. The time only runs while that is so.
		bool is_first_copy = false;
		// False if timing was stopped while it was under way. It still takes its share of the storages.
		bool is_timed = true;
	};
	// What a node pulls besides first copies.
	struct Refill {
		uint64_t power_epoch = 0;
		// Each named by its range 0, in the order in which the node pulls them.
		std::vector<protocol::ValueName> objects;
		std::vector<protocol::ValueName> missing;  // of these, those not in its storage, as last looked at
		ExpectedTransfer copies;
		// The time in which a node could provide what it was pulling, less that in which it started no range.
		double took_s = 0;
	};
	// Their times so far.
	MeasuredPart measured_so_far(const Pull &pull) const;
	MeasuredPart measured_so_far(int node, const Refill &refill) const;

	// ---- what the links and storages carry
	// By provider: the bytes for each of the nodes that take from it.
	using BytesByProvider = std::map<int, double>;
	struct Offer {
		int provider;
		double bytes;
	};
	void advance_by(double seconds);
	double take_unused_uplink_bytes(int node, double seconds);
	// How much of this time the values sent to the node were under way, at an uplink's rate.
	double take_value_seconds(int node, double seconds);
	bool is_loading(int node) const;
	double bytes_for_each_taker(int provider, int takers, double uplink_left, double seconds) const;
	double take_in(int node, std::vector<Offer> offers, size_t max_providers, double missing_bytes, double seconds);
	void advance_pull(Pull &pull, const BytesByProvider &bytes_by_provider, double seconds);
	void advance_refill(int node, Refill &refill, const BytesByProvider &bytes_by_provider, double seconds);

	// ---- a pull
	bool can_provide(int node, const Pull &pull) const;
	bool is_first_copy(const Pull &pull) const;
	bool asks_as_first_copy(const Pull &pull) const;
	const Pull *pull_of(int node) const;  // nullptr: none
	int count_pulls_from(int provider) const;
	void drop_pulls_of(int node);

	// ---- a storage being refilled
	void end_refill_if_over(int node, const std::vector<protocol::ValueName> &missing, bool has_first_copy_to_pull);
	void start_refill(int node, const std::vector<protocol::ValueName> &objects);
	std::vector<protocol::ValueName> objects_to_pull(int node) const;
	double bytes_of(const protocol::ValueName &object) const;
	const protocol::ValueName &object_expected_now(const Refill &refill) const;
	bool can_provide(int provider, int taker, const protocol::ValueName &object) const;
	bool can_refill(int provider, int taker) const;
	int count_refills_from(int provider) const;
	bool is_catching_up(int node) const;

	const RecoveryFacts &facts_;
	const GroundTruth &truth_;
	const SimulatedCluster &cluster_;
	const RecoveryRates &rates_;
	MeasuredParts &measured_;

	std::vector<Pull> pulls_;
	std::map<int, Refill> refills_;  // by node
	// By node: the bytes it sent ahead of weights that its uplink has yet to carry.
	std::map<int, double> queued_uplink_bytes_;
	// By the node they are sent to: the bytes of values not yet counted as time (take_value_seconds).
	std::map<int, double> queued_value_bytes_;
	common::IndexedVector<double> values_under_way_s_;  // by node: of the seconds of this advance
	std::map<int, double> storage_lent_s_;              // by node
	Time advanced_until_;                               // the transfers are worked out up to here
};

}  // namespace simulator
