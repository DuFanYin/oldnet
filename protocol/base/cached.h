// Results computed from other state and kept until it changes: by a key (CacheKey) or by a list of what changed
// (ChangeList, base/change_list.h). Verifier checks them against their rules, and EarliestExpiry says when a set must
// be scanned for timeouts.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>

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

// Says when a set must be scanned for things that have expired, where each expires one timeout after a start of its
// own. The time kept here is never later than the earliest start in the set, so nothing expires unnoticed. It may be
// earlier, and then a scan finds nothing.
class EarliestExpiry {
public:
	void add(Time started_at)
	{
		earliest_start_ = is_empty_ ? started_at : std::min(earliest_start_, started_at);
		is_empty_ = false;
	}
	bool may_have_expired(Time now, Duration timeout) const
	{
		return !is_empty_ && earliest_start_ <= now && now - earliest_start_ > timeout;
	}
	// The same, and while nothing may have expired, it checks that none_expired() is true. what: the mismatch if it
	// is not.
	template <class NoneExpired> bool may_have_expired(
		Time now, Duration timeout, const Verifier &verify, NoneExpired &&none_expired, const char *what) const
	{
		if (may_have_expired(now, timeout))
			return true;
		verify.check(none_expired, what);
		return false;
	}
	// After a scan: the set counts as empty, and the caller adds each thing that remains.
	void restart()
	{
		earliest_start_ = no_time;
		is_empty_ = true;
	}
	bool operator==(const EarliestExpiry &) const = default;

private:
	// Until the first scan the set counts as holding a thing that started when the clock did.
	Time earliest_start_;
	bool is_empty_ = false;
};

}  // namespace protocol
