// A request's common checkpoint in an attempt (CommonCheckpoint; docs/protocol.md, "Checkpoints", The common
// checkpoint): a step every shard has a checkpoint of, which the client tells the nodes in its polls, and the level below
// it, the one it told before in the attempt (keep_level_below). Older checkpoints go (Drop). Both belong to an attempt:
// they are its start when it begins. The client moves it on (moves_to); a node takes only greater ones, from a poll of
// its attempt (heard).
#pragma once
#include <algorithm>
#include <cstdint>

namespace protocol {

class CommonCheckpoint {
public:
	int32_t common() const { return common_; }
	int32_t below() const { return below_; }
	// older checkpoints go: those older than the level below, or without keep_level_below than the common checkpoint
	int32_t drop_line(bool keep_level_below) const { return keep_level_below ? below_ : common_; }

	// an attempt from step `start` begins
	void attempt_begins(int32_t start) { common_ = below_ = start; }
	// the client tells `next` from now on in the attempt (never a lower one): the one it told before is the level below
	void moves_to(int32_t next)
	{
		if (next != common_) {
			below_ = common_;
			common_ = next;
		}
	}
	// a poll of the attempt told these: only greater ones are taken, the level below never above the common checkpoint
	void heard(int32_t common, int32_t below)
	{
		common_ = std::max(common_, common);
		below_ = std::max(below_, std::min(below, common_));
	}

private:
	int32_t common_ = -1;
	int32_t below_ = -1;
};

}	// namespace protocol
