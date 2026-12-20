// What a request waits for at this node (value_wait.h).
#include "protocol/node/values/value_wait.h"

#include <algorithm>

namespace protocol {

bool ValueWait::wait_for(std::vector<ValueName> w, uint64_t now)
{
	if (w == values_)
		return false;
	auto of_step = [](std::vector<ValueName> v) {
		std::erase_if(v, [](const ValueName &n) { return n.kind == v_checkpoint; });
		return v;
	};
	const bool still_lost = lost_ && of_step(w) == of_step(values_);
	values_ = std::move(w);
	unblock(now);
	lost_ = still_lost;
	return true;
}

void ValueWait::wait_ends(uint64_t now)
{
	unblock(now);
	values_.clear();
}

void ValueWait::unblock(uint64_t now)
{
	began_ = now;
	lost_ = false;
}

}	// namespace protocol
