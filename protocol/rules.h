// The spec's definitions (spec/integrated/Integrated.tla) for one lane's request, over what a coordinator believes: every
// fresh node's record stands for that node (the spec's world w). The coordinator alone asks these: it hears every node, so "no believed
// node holds it" is said only where every node has been heard. Step by step, as the spec has them: a step's
// all-reduces are one (a node that made the step keeps their sums), and what a node holds follows from its record
// (Graph::holds). A part a node holds is never counted: a shard's part counts as lost once the shard is past its step
// and no node of the stage keeps the sum, which may judge a value lost that a node still holds (one recomputation
// more), never one held that is lost.
#pragma once
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/graph.h"
#include "protocol/request_steps.h"

namespace protocol {

// WorksFrom: the step a node works from in the attempt a lane is told, by the attempt it follows and its KV cache
inline int32_t works_from(const Attempt &attempt, int32_t cache, const Told &told)
{
	return attempt == told.attempt && cache != NONE ? cache : told.attempt.start;
}

// GoesOn: it goes on by computing, working from no more than the retention (K steps) before the low watermark: what
// its next step takes is kept
inline bool goes_on(const Attempt &attempt, int32_t cache, const Told &told, int K)
{
	return works_from(attempt, cache, told) >= told.watermark - K;
}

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

	int32_t works_from(const LaneRecord &r) const { return protocol::works_from(r.attempt, r.cache, told); }
	int32_t progress(int32_t q) const;		// ShardProgress
	bool will_make(int32_t q, int32_t i) const { return progress(q) < i; }
	bool goes_on(const LaneRecord &r) const { return protocol::goes_on(r.attempt, r.cache, told, K); }
	int32_t lowest() const;				// LowestProgress
	bool stalled(int32_t q) const;			// Stalled
	std::optional<int32_t> advance() const;		// Advance: the greatest checkpoint step it may complete
	int32_t new_start() const;			// NewStart
	const std::vector<Believed> &serving(int32_t q) const { return serving_[(size_t)q]; }

private:
	std::vector<std::vector<Believed>> serving_;	// by shard: the believed nodes on it
	bool stage_made(int g, int32_t i) const;	// a believed node of stage g made step i and keeps its values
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
