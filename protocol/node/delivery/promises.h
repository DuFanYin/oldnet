// The promises of a request's values (Promises): the nodes that asked about a value this node makes, before it made it,
// while in flight to it, and whether they asked for it (PullMode::ask): told when it is made (PullServing). So the node
// that asked learns of it when it is made, without asking again and again. A promise lapses when the KV cache goes or
// passes the step without it; one of no KV cache (the head's partial sum of a stage before the last), once the last
// stage has done the step (drop_head). It sends, logs and counts nothing.
#pragma once
#include <cstdint>
#include <map>

#include "protocol/msg.h"
#include "protocol/value_roles.h"

namespace protocol {

class Promises {
public:
	// the values promised, in the names' order: each (name, the nodes promised it and whether each asked for it)
	const std::map<ValueName, std::map<int, bool>> &all() const { return of; }
	// node x asked about value n (ask: for it), and this node promises it: the promises of its KV cache's steps up to
	// done lapse first (its KV cache passed them without them)
	void promise(const ValueName &n, int x, bool ask, int32_t done, const ValueRoles &r)
	{
		std::erase_if(of, [&](const auto &p) { return r.behind_kv_cache(p.first, done); });
		bool &a = of[n][x];
		a = a || ask;
	}
	// value n is made: who was promised it, and whether each asked for it; the promises of it go
	std::map<int, bool> take(const ValueName &n)
	{
		auto it = of.find(n);
		if (it == of.end())
			return {};
		std::map<int, bool> askers = std::move(it->second);
		of.erase(it);
		return askers;
	}
	// the KV cache goes: the promises of what it would have made (all: every one; else those of no KV cache stay)
	void kv_cache_dropped(bool all, const ValueRoles &r)
	{
		std::erase_if(of, [&](const auto &p) { return all || r.goes_with_kv_cache(p.first); });
	}
	// on a node of a stage before the last, the promises of the values of no KV cache of the steps up to top, the last
	// stage's (ValueStore::drop_head_values)
	void drop_head(int32_t last_stage_progress, const ValueRoles &r)
	{
		std::erase_if(of, [&](const auto &p) { return r.head_past(p.first, last_stage_progress); });
	}

private:
	std::map<ValueName, std::map<int, bool>> of;	// by name: the nodes promised it, and whether each asked for it
};

}	// namespace protocol
