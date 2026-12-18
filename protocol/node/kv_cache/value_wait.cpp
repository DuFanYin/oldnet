// What a request waits for at this node (value_wait.h).
#include "protocol/node/kv_cache/value_wait.h"

#include <algorithm>

namespace protocol {

bool ValueWait::wait_for(std::vector<ValueName> w, uint64_t now, const Settings &set, ValueStore &values)
{
	if (w == block)
		return false;
	auto of_step = [](std::vector<ValueName> v) {
		std::erase_if(v, [](const ValueName &n) { return n.kind == v_checkpoint; });
		return v;
	};
	const bool still_lost = lost_ && of_step(w) == of_step(block);
	block = std::move(w);
	unblock(now, set, values);
	lost_ = still_lost;
	return true;
}

void ValueWait::wait_ends(uint64_t now, const Settings &set, ValueStore &values)
{
	unblock(now, set, values);
	block.clear();
}

void ValueWait::unblock(uint64_t now, const Settings &set, ValueStore &values)
{
	t_block = now;
	lost_ = false;
	values.wait_changed(now, set);
}

}	// namespace protocol
