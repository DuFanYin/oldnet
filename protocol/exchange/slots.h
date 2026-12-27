// The nodes that give this node, at one time, the values that come several at once and that no step waits for: the
// ranges of a shard's weights or of a stage's tables, and the values that fill a log. They come by its one link down,
// which takes as many links up as Link::givers_at_once: no more nodes than that are asked for such values at once, a
// slot each, and the bound is hard. Whoever was asked keeps its slot while something of what it was asked for may
// still come from it, whether it is asked any more or not: left for another node, or the value whole from elsewhere,
// or no longer wanted.
//
// A slot is free when its node was last asked Timing::slot_void ago: a node gives nothing that is not asked for again
// (Uplink::drain), and by then the last of what it gave has come. Nothing else frees one. Not what the node says: its
// "have not" is overtaken by pieces it handed its link before, and a node heard to have started again may hear the
// last ask in its new life. Nor that all asked of it has come: that would free a slot sooner only of a node that is
// down for longer than a round trip once stopped (one back sooner has forgotten what it sent, and sends it again),
// and measured it saves no time, for a node goes on being asked while it gives.
//
// So a value whose next node has no slot, none being free, waits for one and is asked of no one (Holders::next): the nodes
// that hold slots and give nothing are then asked no more, and their slots are free a slot_void later.
//
// Here too, how many names are asked of each node as a class no step waits for, of all this node's holdings: what each has
// to give behind what steps wait for. Whom one more is asked of goes by it (Holders::holder).
//
// The bound is on the nodes that send at one time. It is this life's: a node that starts again knows none of those it
// asked before, which go on for as long as an ask lasts unrepeated (Timing::said_still) beside those it asks anew.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <vector>

namespace protocol {

class Slots {
public:
	explicit Slots(int most) : most_(most) { slots_.reserve((size_t)most); }
	// Node x may be asked now: it has a slot, or one is free.
	bool may(int32_t x, uint64_t now) const
	{
		int taken = 0;
		for (const Slot &s : slots_)
			if (now < s.until) {
				if (s.node == x)
					return true;
				taken++;
			}
		return taken < most_;
	}
	int taken(uint64_t now) const	// how many slots are taken
	{
		return (int)std::count_if(slots_.begin(), slots_.end(), [&](const Slot &s) { return now < s.until; });
	}
	// Node x is asked now. until: when what it was asked for is void (now and Timing::slot_void).
	void asked(int32_t x, uint64_t now, uint64_t until)
	{
		std::erase_if(slots_, [&](const Slot &s) { return now >= s.until; });
		const auto s = std::find_if(slots_.begin(), slots_.end(), [&](const Slot &o) { return o.node == x; });
		if (s == slots_.end())
			slots_.push_back(Slot{ x, until });
		else
			s->until = until;
	}
	void counts(int32_t x, int by)	// so many names more are asked of x so, or fewer
	{
		if ((in_bulk_[x] += by) == 0)
			in_bulk_.erase(x);
	}
	const std::map<int32_t, int> &in_bulk() const { return in_bulk_; }	// (only nodes of which any is)

private:
	struct Slot {
		int32_t node;
		uint64_t until;
	};
	const int most_;
	std::vector<Slot> slots_;
	std::map<int32_t, int> in_bulk_;

public:
	// memory budget (Node::held_most): a slot each
	static uint64_t held_most(int most) { return (uint64_t)most * sizeof(Slot); }
};

}	// namespace protocol
