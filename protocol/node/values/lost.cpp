// A lost value (lost.h).
#include "protocol/node/values/lost.h"

namespace protocol {

bool lost(const ValueName &n, const std::vector<int> &alive, const Directory &directory, const ValueRoles &r, const ValueStore &values)
{
	if (!r.may_be_lost(n))
		return false;
	const MissingValue *m = values.missing(n);
	if (!m)
		return false;
	bool passed = false;
	for (int x : alive) {
		auto a = m->answers.find(x);
		if (a == m->answers.end() || a->second == PullReply::has || a->second == PullReply::in_flight)
			return false;
		passed = passed || (a->second == PullReply::passed && r.makes(directory[x].shard, n));
	}
	return passed;
}

bool checkpoint_lost(const ValueName &n, const std::vector<int> &alive, const ValueStore &values)
{
	const MissingValue *m = values.missing(n);
	if (!m)
		return false;
	const IncomingValue *k = values.incoming_of(n);
	for (int x : alive) {
		auto a = m->answers.find(x);
		if (a == m->answers.end() || a->second == PullReply::has || a->second == PullReply::in_flight || (k && k->came_from(x)))
			return false;
	}
	return true;
}

}	// namespace protocol
