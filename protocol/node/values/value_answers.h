// What the nodes asked about the values a request waits for at this node answered (ValueAnswers): the evidence of
// who has a value and who will make it again (the integrated model's HeldBelieved), by which a value is judged lost
// (lost.h). It lasts as long as the wait (ValueWait): what it waits for changes, and it goes (clear). Written as the
// answers come (Pulling::answer_in); it sends, logs and counts nothing.
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <set>

#include "protocol/msg.h"
#include "protocol/node/base/node_clock.h"

namespace protocol {

enum class PullReply : uint8_t {	// of a node that did not give a value pulled from it, as it says itself
	none,			// it said nothing
	not_yet,		// it can still make it, or was never to make it
	passed,			// it makes such values and its KV cache is beyond that value (able to progress or not): not kept, and
				// not made again in this attempt
	no_hope,		// it makes such values and has no KV cache that can progress, not beyond that value
	has,			// it has it (name_have): its pieces are pulled from one node that has it
	in_flight,			// ... and it is in flight from it (name_in_flight)
};
// the node said it has the value or that it is coming from it: there is hope of it there
inline bool has_or_coming(PullReply a)
{
	return a == PullReply::has || a == PullReply::in_flight;
}

// a value waited for, by the answers to this node's pulls in this wait: one at least came
struct MissingValue {
	std::map<int, PullReply> answers;	// who answered without it, and how
	// the nodes that said straight (not passed on by another node) that they have it and that none of it is in
	// flight from them (PullReply::has): what they pushed of it to this node came before their answer, or is missing
	// (Pushes::missed)
	std::set<int> said_has;
	uint64_t in_flight_until = 0;	// said to be in flight from a node (PullReply::in_flight): until when, by that node's link up, and
					// missing_timeout_ms (0: none said)
	std::map<int, uint64_t> has_at;	// by node: when it first said it has it (PullReply::has), in this wait
	// a node said it has it
	bool one_has() const
	{
		return std::any_of(answers.begin(), answers.end(), [](const auto &a) { return a.second == PullReply::has; });
	}
};

class ValueAnswers {
public:
	// the answers about value n (nullptr: none came)
	const MissingValue *missing(const ValueName &n) const
	{
		auto it = of.find(n);
		return it != of.end() ? &it->second : nullptr;
	}
	// how node x answered about value n (none: it did not)
	PullReply reply(const ValueName &n, int x) const
	{
		const MissingValue *m = missing(n);
		if (!m)
			return PullReply::none;
		auto a = m->answers.find(x);
		return a != m->answers.end() ? a->second : PullReply::none;
	}
	// a node said it has value n
	bool one_has(const ValueName &n) const
	{
		const MissingValue *m = missing(n);
		return m && m->one_has();
	}
	// node x said straight it has value n, none of it in flight from it
	bool said_has(const ValueName &n, int x) const
	{
		const MissingValue *m = missing(n);
		return m && m->said_has.count(x);
	}
	// a node said value n is in flight here, and its time has not passed
	bool said_in_flight(const ValueName &n, const NodeClock &clock) const
	{
		const MissingValue *m = missing(n);
		return m && m->in_flight_until && !clock.reached(m->in_flight_until);
	}

	// node x answered about value n without it, now: a (until: how long it said n is in flight from it, of
	// PullReply::in_flight; straight: not passed on by another node). True when its answer changed
	bool answer(const ValueName &n, int x, PullReply a, bool straight, uint64_t until, uint64_t now)
	{
		MissingValue &m = of[n];
		if (a == PullReply::in_flight)
			m.in_flight_until = std::max(m.in_flight_until, until);
		else if (a == PullReply::has) {
			m.has_at.try_emplace(x, now);
			if (straight)
				m.said_has.insert(x);
		}
		auto [w, fresh] = m.answers.try_emplace(x, a);
		if (fresh || w->second != a) {	// a checkpoint's location that has not: the next asked at once (BulkPulling::checkpoint_asked)
			w->second = a;
			return true;
		}
		return false;
	}
	// what it waits for changed: every answer goes
	void clear() { of.clear(); }

private:
	std::map<ValueName, MissingValue> of;	// by name: the values answered about
};

}	// namespace protocol
