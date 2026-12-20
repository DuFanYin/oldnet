// A lost value (lost.h).
#include "protocol/node/values/lost.h"

namespace protocol {

bool lost(const ValueName &n, const std::vector<int> &alive, const Directory &directory, const ValueRoles &r, const ValueAnswers &answers)
{
	if (!r.may_be_lost(n))
		return false;
	const MissingValue *m = answers.missing(n);
	if (!m)
		return false;
	bool passed = false;
	for (int x : alive) {
		auto a = m->answers.find(x);
		if (a == m->answers.end() || has_or_coming(a->second))
			return false;
		passed = passed || (a->second == PullReply::passed && r.makes(directory[x].shard, n));
	}
	return passed;
}

bool checkpoint_lost(const ValueName &n, const std::vector<int> &alive, const ValueAnswers &answers, const IncomingValue *k)
{
	const MissingValue *m = answers.missing(n);
	if (!m)
		return false;
	for (int x : alive) {
		auto a = m->answers.find(x);
		if (a == m->answers.end() || has_or_coming(a->second) || (k && k->came_from(x)))
			return false;
	}
	return true;
}

}	// namespace protocol
