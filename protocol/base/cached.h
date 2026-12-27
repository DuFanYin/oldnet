// Cached results: computed from other state and kept between inputs. A result is recomputed when its key changes
// (CacheKey), or repaired from the node's list of changes (ChangeList). Verifier checks it against its rule.
// EarliestExpiry limits how often a set is scanned for timeouts.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// The key under which a cached result was last computed. The result is recomputed when the key differs, and only then.
template <class Key> class CacheKey {
public:
	CacheKey() = default;
	explicit CacheKey(const Key &key)
		: key_(key)
	{
	}
	bool matches(const Key &key) const { return key_ && *key_ == key; }
	void set(const Key &key) { key_ = key; }
	// Makes `key` the last one. Returns whether it differs from the one before.
	bool update(const Key &key)
	{
		if (matches(key))
			return false;
		key_ = key;
		return true;
	}

private:
	std::optional<Key> key_;
};

// What changed since the node last reconciled its state. Whoever changes state appends here. Only Node::reconcile takes
// the lists, each at a fixed point.
struct ChangeList {
	std::vector<int32_t> changed_nodes;        // nodes whose record, freshness or liveness changed
	std::vector<ValueName> held_changed;       // values of the run that became held or were dropped
	std::vector<ValueName> new_header_values;  // the request and tokens that came into the headers' memory
	std::vector<ValueName> arriving_changed;   // names whose pieces started or stopped arriving
	// Step values put into the run's memory, one entry per put, even if the value was held before (`held_changed`
	// has only those that were not).
	std::vector<ValueName> run_value_puts;
	// values read from storage for other nodes
	std::vector<ValueName> weights_read_for_peers, logs_read_for_peers;
	template <class T> static std::vector<T> take(std::vector<T> &list) { return std::exchange(list, {}); }
	// The run was replaced: what changed in the old one says nothing about the new one.
	void clear_run()
	{
		held_changed.clear();
		arriving_changed.clear();
		run_value_puts.clear();
	}
};

// Checks cached results when Settings::verify is on. A result that differs from its rule is reported, and the process
// aborts. Nothing else compares or aborts.
class Verifier {
public:
	// report: writes the mismatch, before the abort
	Verifier(bool on, std::function<void(const std::string &)> report)
		: on_(on),
		  report_(std::move(report))
	{
	}
	bool is_on() const { return on_; }
	// rule() must be true. what: the mismatch, as a string or as a callable that returns one.
	template <class Rule, class What> void check(Rule &&rule, What &&what) const
	{
		if (!on_ || rule())
			return;
		if (report_) {
			if constexpr (std::is_invocable_v<What>)
				report_(what());
			else
				report_(std::string(what));
		}
		std::abort();
	}

private:
	const bool on_;
	const std::function<void(const std::string &)> report_;
};

constexpr uint64_t no_time = ~0ull;  // the earliest time of an empty set
// For a set of things that each expire one timeout after a time of their own. It keeps a time no later than the
// earliest of theirs, so the set is scanned only when one may have expired, not on every input. After a scan it is
// exactly the earliest. It starts at 0, so the first scan comes once a timeout has passed.
class EarliestExpiry {
public:
	void add(uint64_t started_at)
	{
		earliest_start_ = std::min(earliest_start_, started_at);
	}  // a thing with this start is now in the set
	bool may_have_expired(uint64_t now, uint64_t timeout) const
	{
		return earliest_start_ <= now && now - earliest_start_ > timeout;
	}
	// The same. While nothing may have expired, `verify` also checks none_expired(): that nothing in the set has.
	// what: the mismatch.
	template <class NoneExpired> bool may_have_expired(uint64_t now, uint64_t timeout, const Verifier &verify,
		NoneExpired &&none_expired, const char *what) const
	{
		if (may_have_expired(now, timeout))
			return true;
		verify.check(none_expired, what);
		return false;
	}
	// After a scan: the earliest time of the things that remain (no_time: none remain).
	void reset_to(uint64_t earliest_start) { earliest_start_ = earliest_start; }
	bool operator==(const EarliestExpiry &) const = default;

private:
	uint64_t earliest_start_ = 0;
};

}  // namespace protocol
