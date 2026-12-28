// Results computed from other state and kept until it changes: by a key (CacheKey) or by a list of what changed
// (ChangeList). Verifier checks them against their rules, and EarliestExpiry says when a set must be scanned for
// timeouts.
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

// The key that a cached result was last computed for. Until one is set, no key matches.
template <class Key> class CacheKey {
public:
	CacheKey() = default;
	explicit CacheKey(const Key &key)
		: key_(key)
	{
	}
	bool matches(const Key &key) const { return key_ && *key_ == key; }
	void set(const Key &key) { key_ = key; }
	// Sets the key. Returns whether it differs from the last one, so that the result must be computed again.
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

// What changed since the node last reconciled its state. Whoever changes such state appends here; only Node::reconcile
// takes the lists.
struct ChangeList {
	std::vector<int32_t> changed_nodes;        // nodes whose record, freshness or liveness changed
	std::vector<ValueName> held_changed;       // values of the run that became held or were dropped
	std::vector<ValueName> new_header_values;  // the request and tokens that came into the headers' memory
	std::vector<ValueName> arriving_changed;   // names whose pieces started or stopped arriving
	// Step values put into the run's memory, one entry for each put. One that was held before is only here, not in
	// held_changed.
	std::vector<ValueName> run_value_puts;
	// Read from storage for other nodes: ranges of weights and tables; logged values, table rows, the request and
	// tokens.
	std::vector<ValueName> weights_read_for_peers, logs_read_for_peers;
	template <class T> static std::vector<T> take(std::vector<T> &list) { return std::exchange(list, {}); }
	// For a run that is replaced: its changes say nothing about the next one.
	void clear_run()
	{
		held_changed.clear();
		arriving_changed.clear();
		run_value_puts.clear();
	}
};

// Checks cached results against their rules when Settings::verify is on. A result that differs is reported, and the
// process aborts.
class Verifier {
public:
	// report: writes out a mismatch, before the abort.
	Verifier(bool on, std::function<void(const std::string &)> report)
		: on_(on),
		  report_(std::move(report))
	{
	}
	bool is_on() const { return on_; }
	// rule() must be true. It is not called while the checks are off. what: the mismatch, as a string or as a
	// callable that returns one.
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
// Says when a set must be scanned for things that have expired, where each expires one timeout after a start of its
// own. The time kept here is never later than the earliest start in the set, so nothing expires unnoticed. It may be
// earlier, and then a scan finds nothing.
class EarliestExpiry {
public:
	void add(uint64_t started_at) { earliest_start_ = std::min(earliest_start_, started_at); }
	bool may_have_expired(uint64_t now, uint64_t timeout) const
	{
		return earliest_start_ <= now && now - earliest_start_ > timeout;
	}
	// The same, and while nothing may have expired, it checks that none_expired() is true. what: the mismatch if it
	// is not.
	template <class NoneExpired> bool may_have_expired(uint64_t now, uint64_t timeout, const Verifier &verify,
		NoneExpired &&none_expired, const char *what) const
	{
		if (may_have_expired(now, timeout))
			return true;
		verify.check(none_expired, what);
		return false;
	}
	// After a scan: the earliest start among the things that remain (no_time: none remain).
	void reset_to(uint64_t earliest_start) { earliest_start_ = earliest_start; }
	bool operator==(const EarliestExpiry &) const = default;

private:
	uint64_t earliest_start_ = 0;
};

}  // namespace protocol
