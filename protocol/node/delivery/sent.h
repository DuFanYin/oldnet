// Where a request's values went from this node (Sent): of each value it keeps, the nodes it went to and until when it is
// in flight to each, those it was pushed to, and when its push left this node's link up. Written by the rules that
// send it (PullServing as it gives a value pulled; Pushing, above, through these methods as it pushes) and read by
// them. Where a value went is of the instance kept (Value::instance): a value kept in place of another, or kept again after it
// went, starts with none; what is of an instance no longer kept is forgotten (forget_gone). It sends, logs and counts nothing.
#pragma once
#include <cstdint>
#include <map>
#include <set>

#include "protocol/msg.h"
#include "protocol/node/values/value_store.h"

namespace protocol {

struct ValueDestinations {
	// when its push left this node's link up (as this node reckons; 0: not pushed)
	uint64_t out() const { return out_; }
	// it went to node x and is in flight until it leaves this node's link up: not sent there again before
	bool in_flight(int x, uint64_t now) const
	{
		auto a = sent.find(x);
		return a != sent.end() && now < a->second;
	}
	// this node's push of it went to node x (Pushing to the late)
	bool pushed_to(int x) const { return pushed.count(x) > 0; }

private:
	friend class Sent;
	uint64_t instance = 0;	// the instance of the value it is of (Value::instance)
	uint64_t out_ = 0;
	std::map<int, uint64_t> sent;	// the nodes it went to, and when it leaves this node's link up
	std::set<int> pushed;		// ... of them, those it was pushed to
};

class Sent {
public:
	// where value n, kept as v, went (none: nowhere)
	const ValueDestinations &of(const ValueName &n, const Value &v) const
	{
		static const ValueDestinations none;
		auto it = of_.find(n);
		return it != of_.end() && it->second.instance == v.instance ? it->second : none;
	}
	// value n, kept as v, went to node x, in flight until `until` (as this node reckons when it leaves its link up)
	void record_sent(const ValueName &n, const Value &v, int x, uint64_t until) { at(n, v).sent[x] = until; }
	// ... pushed there (ValueDestinations::pushed_to)
	void push_went(const ValueName &n, const Value &v, int x, uint64_t until)
	{
		ValueDestinations &d = at(n, v);
		d.sent[x] = until;
		d.pushed.insert(x);
	}
	// ... its push leaves this node's link up at t (ValueDestinations::out)
	void push_leaves(const ValueName &n, const Value &v, uint64_t t) { at(n, v).out_ = t; }
	// Pushing to the late: sum n, which this node keeps, stands for this node's partial sum p (ValueRoles::stands_for),
	// so where that was pushed, and when it went out, the sum was too; unless the sum was pushed itself (or p is gone)
	void carry_pushes(const ValueStore &values, const ValueName &n, const ValueName &p)
	{
		const Value *own = values.of(p);
		if (!own)
			return;
		const ValueDestinations &from = of(p, *own);
		ValueDestinations &sum = at(n, values.at(n));
		if (sum.pushed.empty()) {
			sum.pushed = from.pushed;
			sum.out_ = from.out_;
		}
	}
	// what is of a value no longer kept, or of an instance kept no more, goes
	void forget_gone(const ValueStore &values)
	{
		std::erase_if(of_, [&](const auto &d) {
			const Value *v = values.of(d.first);
			return !v || v->instance != d.second.instance;
		});
	}

private:
	std::map<ValueName, ValueDestinations> of_;	// by name: where the instance kept went

	// where value n, kept as v, went, to change: none yet if of another instance
	ValueDestinations &at(const ValueName &n, const Value &v)
	{
		ValueDestinations &d = of_[n];
		if (d.instance != v.instance) {
			d = ValueDestinations{};
			d.instance = v.instance;
		}
		return d;
	}
};

}	// namespace protocol
