// Catching up (CatchingUp; docs/protocol.md, "Catching up"): a node that took a KV cache is catching up until it begins
// a step whose input it did not pull whole (an input pulled whole shows that its push did not come, not that this node
// is behind: a cut from the pushing node makes a node pull every input whole, level with the others or ahead); caught
// up, it says so in the next record it tells its neighbours, and catches up no more. Delivery's: what pushing
// reads of a node's state (catching_up, pushing_nodes.h), written by the loop and by pulling. It sends, logs and counts
// nothing.
#pragma once
#include <algorithm>
#include <cstdint>

#include "protocol/request_steps.h"

namespace protocol {

class CatchingUp {
public:
	// it took a KV cache, and has not begun a step since whose input it did not pull whole
	bool catching_up() const { return catching; }
	// ... it has, and its record has not said so yet (the next record it tells its neighbours does)
	bool caught_up() const { return caught; }

	// it begins to catch up (it took a KV cache): true if it was not catching up already
	bool begins()
	{
		caught = false;
		if (catching)
			return false;
		catching = true;
		return true;
	}
	// step i begins: caught up, if it was catching up, once its input came without a pull of it whole
	void step_begins(int32_t i)
	{
		if (catching && pulled != i)
			caught = true;
	}
	// a value of step i's input (ValueRoles::step_input) was pulled whole
	void pulled_whole(int32_t i) { pulled = std::max(pulled, i); }
	// its record said it caught up, or a new attempt began
	void ends()
	{
		catching = caught = false;
		pulled = no_step;
	}

private:
	bool catching = false, caught = false;
	int32_t pulled = no_step;	// the last step whose input it pulled whole
};

}	// namespace protocol
