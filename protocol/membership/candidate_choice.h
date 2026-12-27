// Picks one node among candidates, by a preference the caller gives each (CandidateChoice).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

struct ChosenCandidate {
	int32_t node = no_node;  // no_node: there was no candidate
	int preference = 0;      // the preference it was added with
};

// Add the candidates one at a time, each with a preference (0: not a candidate). Only those with the highest preference
// seen are kept. choose() takes one of them, in this order:
// - the node asked last, so that a value keeps coming from one node;
// - the asker's counterpart, so that the askers of one value each ask a different node;
// - the one at index `rotation_offset` modulo their number, which spreads the other askers over the rest.
class CandidateChoice {
public:
	// no_node for either: there is none.
	CandidateChoice(int32_t last_asked, int32_t counterpart)
		: last_asked_(last_asked),
		  counterpart_(counterpart)
	{
	}

	void add(int32_t node, int preference)
	{
		if (preference == 0 || preference < best_preference_)
			return;
		if (preference > best_preference_) {
			best_preference_ = preference;
			has_last_asked_ = false;
			best_.clear();
		}
		has_last_asked_ = has_last_asked_ || node == last_asked_;
		best_.push_back(node);
	}

	ChosenCandidate choose(uint32_t rotation_offset) const
	{
		if (best_.empty())
			return { .node = no_node, .preference = best_preference_ };
		if (has_last_asked_)
			return { .node = last_asked_, .preference = best_preference_ };
		if (std::find(best_.begin(), best_.end(), counterpart_) != best_.end())
			return { .node = counterpart_, .preference = best_preference_ };
		return { .node = best_[rotation_offset % best_.size()], .preference = best_preference_ };
	}
	// As above, but in the last case it takes the node with the least load_of(node): among equals, the first from
	// index `rotation_offset` on.
	template <class LoadOf> ChosenCandidate choose(uint32_t rotation_offset, LoadOf &&load_of) const
	{
		ChosenCandidate chosen = choose(rotation_offset);
		if (chosen.node == no_node || chosen.node == last_asked_ || chosen.node == counterpart_)
			return chosen;
		for (size_t offset = 1; offset < best_.size(); offset++) {
			const int32_t node = best_[(rotation_offset + offset) % best_.size()];
			if (load_of(node) < load_of(chosen.node))
				chosen.node = node;
		}
		return chosen;
	}

private:
	const int32_t last_asked_;
	const int32_t counterpart_;
	int best_preference_ = 0;
	bool has_last_asked_ = false;  // the node asked last is in best_
	std::vector<int32_t> best_;    // the candidates with best_preference_, in the order added
};

}  // namespace protocol
