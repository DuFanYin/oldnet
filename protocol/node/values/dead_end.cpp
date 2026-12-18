// A dead end (dead_end.h).
#include "protocol/node/values/dead_end.h"

namespace protocol {

bool dead_end(const ValueName &n, const std::vector<int> &there, const Directory &directory, const ValueRoles &r, const ValueStore &values)
{
	if (!r.may_dead_end(n))
		return false;
	const MissingValue *m = values.missing(n);
	if (!m)
		return false;
	bool passed = false;
	for (int x : there) {
		auto a = m->answers.find(x);
		if (a == m->answers.end() || a->second == HAS || a->second == COMING)
			return false;
		passed = passed || (a->second == PASSED && r.makes(directory[x].shard, n));
	}
	return passed;
}

bool checkpoint_dead_end(const ValueName &n, const std::vector<int> &there, const ValueStore &values)
{
	const MissingValue *m = values.missing(n);
	if (!m)
		return false;
	const IncomingValue *k = values.coming_of(n);
	for (int x : there) {
		auto a = m->answers.find(x);
		if (a == m->answers.end() || a->second == HAS || a->second == COMING || (k && k->came_from(x)))
			return false;
	}
	return true;
}

}	// namespace protocol
