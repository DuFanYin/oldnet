// Tests of cached results (protocol/base/cached.h): recomputing on a new key, the list of changes, and the check of a
// cached result against its rule.
#include "protocol/base/cached.h"

#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tests/check.h"

using namespace protocol;

// A result is recomputed when the key differs from the last one, and only then.
TEST(cached_recomputes_only_when_the_key_changes)
{
	CacheKey<int> key;
	CHECK(!key.matches(0) && key.update(0));  // nothing was computed yet
	CHECK(key.matches(0) && !key.update(0));
	CHECK(key.update(1) && !key.update(1) && !key.matches(0));
	key.set(5);
	CHECK(key.matches(5) && !key.update(5));
	struct Key {
		int a;
		uint64_t b;
		bool operator==(const Key &) const = default;
	};
	CacheKey<Key> struct_key;
	CHECK(struct_key.update({ 1, 2 }) && !struct_key.update({ 1, 2 }) && struct_key.update({ 1, 3 }));
	const CacheKey<int> computed(7);  // as if already computed under this key
	CHECK(computed.matches(7) && !computed.matches(0));
}

// Taking a list leaves it empty. When the run is replaced, only its own changes are cleared.
TEST(cached_change_lists_are_empty_once_taken)
{
	const RequestId request{ 9, 1 };
	ChangeList changes;
	changes.changed_nodes = { 3, 1 };
	changes.held_changed = { token_name(request, 1) };
	changes.new_header_values = { request_name(request) };
	changes.arriving_changed = { token_name(request, 2) };
	changes.run_value_puts = { token_name(request, 3) };
	changes.logs_read_for_peers = { token_name(request, 4) };
	CHECK(ChangeList::take(changes.changed_nodes) == (std::vector<int32_t>{ 3, 1 }));
	CHECK(changes.changed_nodes.empty() && ChangeList::take(changes.changed_nodes).empty());
	changes.clear_run();
	CHECK(changes.held_changed.empty() && changes.arriving_changed.empty() && changes.run_value_puts.empty());
	CHECK(changes.new_header_values.size() == 1 && changes.logs_read_for_peers.size() == 1);
}

// When verifying, a rule that does not hold is reported and the process aborts. Otherwise the rule is not even
// evaluated.
TEST(cached_verifier_reports_a_mismatch_and_aborts)
{
	std::string reported;
	int evaluations = 0;
	const auto rule = [&](bool holds) {
		return [&evaluations, holds] {
			evaluations++;
			return holds;
		};
	};
	const Verifier off(false, [&](const std::string &what) { reported = what; });
	off.check(rule(false), "never");
	CHECK(!off.is_on() && evaluations == 0 && reported.empty());
	const Verifier on(true, [&](const std::string &what) { reported = what; });
	on.check(rule(true), "never");
	CHECK(on.is_on() && evaluations == 1 && reported.empty());
	// a mismatch, in a child process: the report is written, then the process aborts
	int fd[2];
	CHECK(pipe(fd) == 0);
	const pid_t child = fork();
	if (child == 0) {
		struct rlimit none{ 0, 0 };
		setrlimit(RLIMIT_CORE, &none);
		const Verifier verifier(
			true, [&](const std::string &what) { (void)!write(fd[1], what.data(), what.size()); });
		verifier.check(rule(false), [] { return std::string("the kept is not the rule's"); });
		_exit(0);
	}
	close(fd[1]);
	int status = 0;
	waitpid(child, &status, 0);
	char buf[64] = {};
	const ssize_t n = read(fd[0], buf, sizeof buf - 1);
	close(fd[0]);
	CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && n > 0 &&
		std::string(buf) == "the kept is not the rule's");
}

// A member may have expired once the earliest time is more than a timeout ago, and not at exactly a timeout. An empty
// set never has one. Before the first scan, one may have expired once a timeout has passed. Adding a later time changes
// nothing. While none may have expired, the rule that none has is checked.
TEST(cached_expiry_says_when_to_scan)
{
	EarliestExpiry earliest;
	CHECK(!earliest.may_have_expired(1000, 1000) && earliest.may_have_expired(1001, 1000));
	earliest.reset_to(100);
	earliest.add(300);
	CHECK(!earliest.may_have_expired(1100, 1000) && earliest.may_have_expired(1101, 1000) &&
		!earliest.may_have_expired(50, 1000));
	earliest.add(40);
	CHECK(earliest.may_have_expired(1041, 1000) && !earliest.may_have_expired(1040, 1000));
	earliest.reset_to(no_time);
	CHECK(!earliest.may_have_expired(1001, 1000) && !earliest.may_have_expired(no_time, 1000));
	earliest.add(500);
	int checked = 0;
	const Verifier verify{ true, {} }, off{ false, {} };
	const auto none_expired = [&] { return ++checked > 0; };
	CHECK(!earliest.may_have_expired(1500, 1000, verify, none_expired, "one was to go") && checked == 1);
	CHECK(earliest.may_have_expired(1501, 1000, verify, none_expired, "one was to go") && checked == 1);
	CHECK(!earliest.may_have_expired(1500, 1000, off, none_expired, "one was to go") && checked == 1);
}
