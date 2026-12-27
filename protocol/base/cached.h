// Cached results: state computed from other state and kept between inputs. Recomputed only when its key changes
// (OnChange) or repaired from the node's one list of changes (Changes); checked against its rule when verifying
// (Verifier). Earliest bounds how often a set is scanned for timeouts.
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

// The key a cached result was last computed under: it is recomputed when the key differs, and only then.
template <class Key> class OnChange {
public:
	OnChange() = default;
	explicit OnChange(const Key &key) : key_(key) {}
	bool empty() const { return !key_; }	// nothing was computed yet
	bool is(const Key &key) const { return key_ && *key_ == key; }
	void set(const Key &key) { key_ = key; }
	// Whether `key` differs from the last one; it becomes the last one.
	bool changed(const Key &key)
	{
		if (is(key))
			return false;
		key_ = key;
		return true;
	}

private:
	std::optional<Key> key_;
};

// What changed since the node last settled. Whoever changes state appends here; the node's settle takes each list, at
// a fixed point, and nothing else does.
struct Changes {
	std::vector<int32_t> peers;	// nodes whose word, freshness or presence changed
	std::vector<Name> held;		// the run's values that came to be held or were dropped
	std::vector<Name> header;	// the request and tokens that came into the header's memory
	std::vector<Name> coming;	// names whose pieces started or stopped arriving
	// Step values put into the run's memory, one entry per put: made by its step, received from another node, or
	// read from its log; whether or not the name was held before (`held` has only those that were not).
	std::vector<Name> put;
	// values read from storage for others, by the Reads that read them
	std::vector<Name> read_weights, read_logs;
	template <class T> static std::vector<T> take(std::vector<T> &list) { return std::exchange(list, {}); }
	// The run is replaced: what was noted of the old one says nothing of the new.
	void run_over()
	{
		held.clear();
		coming.clear();
		put.clear();
	}
};

// Settings::verify: derived state is recomputed by its rule and compared; a mismatch is reported and the process
// aborts. The comparison and the abort are here and nowhere else.
class Verifier {
public:
	// report: where a mismatch is written before the abort
	Verifier(bool on, std::function<void(const std::string &)> report) : on_(on), report_(std::move(report)) {}
	bool on() const { return on_; }
	// rule() must hold. what: the mismatch, a string or a callable giving one.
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

// For a set of things that each expire one timeout after a time of their own: a time no later than the earliest of
// theirs, so the set is scanned only when one may have expired, not on every input. After a scan it is exactly that
// earliest time; before the first scan it is 0, so the first scan comes once a timeout has passed.
constexpr uint64_t no_time = ~0ull;	// the earliest of none
class Earliest {
public:
	void note(uint64_t t) { since_ = std::min(since_, t); }	// one of them has this time now
	// one may have expired
	bool due(uint64_t now, uint64_t timeout) const { return since_ <= now && now - since_ > timeout; }
	// The same; and while it is not due, verifying checks none_goes(): that none of them has expired (what: the
	// mismatch).
	template <class NoneGoes> bool due(uint64_t now, uint64_t timeout, const Verifier &verify, NoneGoes &&none_goes, const char *what) const
	{
		if (due(now, timeout))
			return true;
		verify.check(none_goes, what);
		return false;
	}
	// a scan was done: the earliest time among those that remain
	void looked(uint64_t earliest) { since_ = earliest; }
	bool operator==(const Earliest &) const = default;

private:
	uint64_t since_ = 0;
};

}	// namespace protocol
