// The spec's definitions (spec/integrated/Integrated.tla) for one lane's request, over what a coordinator believes: every
// fresh node's record stands for that node (the spec's world w). The coordinator alone asks these: it hears every node, so "no believed
// node holds it" is said only where every node has been heard. Step by step, as the spec has them: a step's
// all-reduces are one (a node that made the step keeps their sums), and what a node holds follows from its record
// (Graph::holds). A part a node holds is never counted: a shard's part counts as lost once no node of the shard is to
// make its step and no node of the stage keeps the sum, which may judge a value lost that a node still holds (one
// recomputation more), never one held that is lost. Whether a value will be made is asked of each node's record by
// itself: the records are each of its own age, and how far one node says it has come says nothing of what another
// holds.
#pragma once
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/graph.h"
#include "protocol/request_steps.h"

namespace protocol {

// what a believed node says of itself, and of the lane (at_start: one not told of its request yet)
struct Believed {
	int32_t node;
	const Self *self;
	const LaneRecord *rec;
};

class View {
public:
	// believed: every fresh node, this node among them; what they say is the caller's, and stays while the view does
	View(const Graph &graph, const RequestSteps &steps, const Told &told, int K, std::vector<Believed> &&believed);
	const Graph &graph;
	const RequestSteps &steps;
	const Told &told;
	const int K;
	const std::vector<Believed> believed;

	int32_t works_from(const LaneRecord &r) const { return protocol::works_from(r, told); }	// WorksFrom (graph.h)
	int32_t progress(int32_t q) const;		// ShardProgress
	bool to_come(int32_t q, int32_t i) const { return progress(q) < i; }	// ToCome
	bool goes_on(int32_t q, const LaneRecord &r) const { return graph.goes_on(q, r.attempt, r.cache, told, K); }	// GoesOn, of a node on shard q
	bool will_make(int32_t q, int32_t i) const;	// WillMake
	int32_t lowest() const;				// LowestProgress
	bool stalled(int32_t q) const;			// Stalled
	// Advance: what the believed nodes' storages hold of the request's checkpoints after the completed one, their tokens
	// collected. The spec completes any checkpoint every shard's storage holds; the coordinator names one first
	// (Told::completing), so that the copies kept off the shards are all of that one, and completes that one
	struct Checkpoints {
		// by step: the shards a believed node stores it of; of them those a node off the shard does (a copy)
		struct Of {
			std::set<int32_t> shards, copied;
		};
		std::map<int32_t, Of> at;
		std::set<int32_t> copies_kept;	// the shards a believed node off them keeps copies of (Layout::keeps_copies)
		int S = 0;
		// every shard's of step c is stored: one that may be the one being completed, and stays it
		bool of_every_shard(int32_t c) const;
		// ... and, of each shard copies are kept of, by a node off it too: it is completed. The nodes a shard goes to once
		// its own are lost have it, and the completed checkpoint is never lost alone
		bool complete(int32_t c) const;
		// the latest step after `after` every shard's is stored of: the next to be the one being completed
		std::optional<int32_t> latest(int32_t after) const;
	};
	// copies: whether the group keeps them (Terms::checkpoint_copies); without, no shard's are counted on
	Checkpoints checkpoints(bool copies) const;
	int32_t new_start() const;			// NewStart
	const std::vector<Believed> &serving(int32_t q) const { return serving_[(size_t)q]; }

private:
	std::vector<std::vector<Believed>> serving_;	// by shard: the believed nodes on it
	// the believed nodes that hold what they made with a KV cache they let go of (LaneRecord::made): wherever they are
	// now, what they made counts as held (HeldBelieved; the spec's Assign leaves a node its values)
	std::vector<Believed> made_before_;
	bool stage_made(int g, int32_t i) const;	// a believed node made step i of stage g and keeps its values
	bool handoff_part_held(int32_t q, int32_t i) const;
	bool token_held(int32_t i) const;
	bool handed_lost(int g, int32_t i) const;	// HandedLost
	bool handoff_lost(int g, int32_t i) const;	// SumLost of the handoff
	bool input_lost(int g, int32_t i) const;	// InputLost
	bool can_progress_from(int32_t q, int32_t j) const;	// CanProgressFrom
	bool stored_believed(int32_t q, int32_t k) const;	// StoredBelieved
	bool can_progress(const Believed &n, int32_t i0) const;	// NodeCanProgress
	bool output_used(int g, int32_t i) const;	// OutputUsed
	bool must_make(int32_t q, int32_t i) const;	// MustMake
};

// the checkpoint steps of a request: its prompt's last step, then every `every` steps (0: none)
inline bool checkpoint_step(const RequestSteps &s, int every, int32_t i)
{
	return every > 0 && i >= s.M() - 1 && (i - (s.M() - 1)) % every == 0 && i < s.L();
}

}	// namespace protocol
