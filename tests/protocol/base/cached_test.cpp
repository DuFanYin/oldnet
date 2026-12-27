// Tests of the mechanism for derived state (protocol/base/cached.h): work redone when its key changes, the one list of
// what changed, and the check of derived state against its rule.
#include "protocol/base/cached.h"

#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include "tests/check.h"

using namespace protocol;

// the work is redone when the key differs from the last one, and only then
TEST(cached_on_change)
{
	OnChange<int> c;
	CHECK(c.empty() && !c.is(0) && c.changed(0) && !c.empty() && c.is(0) && !c.changed(0) && c.changed(1) && !c.changed(1) && !c.is(0));
	c.set(5);
	CHECK(c.is(5) && !c.changed(5));
	struct Key {
		int a;
		uint64_t b;
		bool operator==(const Key &) const = default;
	};
	OnChange<Key> k;
	CHECK(k.changed({ 1, 2 }) && !k.changed({ 1, 2 }) && k.changed({ 1, 3 }));
	const OnChange<int> from(7);	// as computed by a key already
	CHECK(!from.empty() && from.is(7));
}

// a list is taken whole and left empty; a run replaced takes its notes with it, and no other's
TEST(cached_changes)
{
	const RequestId r{ 9, 1 };
	Changes c;
	c.peers = { 3, 1 };
	c.held = { token_name(r, 1) };
	c.header = { request_name(r) };
	c.coming = { token_name(r, 2) };
	c.put = { token_name(r, 3) };
	c.read_logs = { token_name(r, 4) };
	CHECK(Changes::take(c.peers) == (std::vector<int32_t>{ 3, 1 }) && c.peers.empty() && Changes::take(c.peers).empty());
	c.run_over();
	CHECK(c.held.empty() && c.coming.empty() && c.put.empty() && c.header.size() == 1 && c.read_logs.size() == 1);
}

// verifying, a rule that does not hold is reported and the process aborts; not verifying, the rule is not even asked
TEST(cached_verifier)
{
	std::string said;
	int asked = 0;
	const auto rule = [&](bool holds) {
		return [&asked, holds] {
			asked++;
			return holds;
		};
	};
	const Verifier off(false, [&](const std::string &what) { said = what; });
	off.check(rule(false), "never");
	CHECK(!off.on() && asked == 0 && said.empty());
	const Verifier on(true, [&](const std::string &what) { said = what; });
	on.check(rule(true), "never");
	CHECK(on.on() && asked == 1 && said.empty());
	// the mismatch, in a child: its report is written, then it aborts
	int fd[2];
	CHECK(pipe(fd) == 0);
	const pid_t child = fork();
	if (child == 0) {
		struct rlimit none{ 0, 0 };
		setrlimit(RLIMIT_CORE, &none);
		const Verifier v(true, [&](const std::string &what) { (void)!write(fd[1], what.data(), what.size()); });
		v.check(rule(false), [] { return std::string("the kept is not the rule's"); });
		_exit(0);
	}
	close(fd[1]);
	int status = 0;
	waitpid(child, &status, 0);
	char buf[64] = {};
	const ssize_t n = read(fd[0], buf, sizeof buf - 1);
	close(fd[0]);
	CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT && n > 0 && std::string(buf) == "the kept is not the rule's");
}

// What goes a timeout after a time of its own may have gone once the earliest of those times is more than a timeout
// ago, and not at just a timeout; with none left, never. Before any was looked through, once a timeout is past. A time
// noted after the earliest does not move it; while none may have gone, the rule that none goes is checked
TEST(cached_earliest_says_when_to_look)
{
	Earliest e;
	CHECK(!e.due(1000, 1000) && e.due(1001, 1000));
	e.looked(100);
	e.note(300);
	CHECK(!e.due(1100, 1000) && e.due(1101, 1000) && !e.due(50, 1000));
	e.note(40);
	CHECK(e.due(1041, 1000) && !e.due(1040, 1000));
	e.looked(no_time);
	CHECK(!e.due(1001, 1000) && !e.due(no_time, 1000));
	e.note(500);
	int checked = 0;
	const Verifier verify{ true, {} }, off{ false, {} };
	const auto none_goes = [&] { return ++checked > 0; };
	CHECK(!e.due(1500, 1000, verify, none_goes, "one was to go") && checked == 1);
	CHECK(e.due(1501, 1000, verify, none_goes, "one was to go") && checked == 1);
	CHECK(!e.due(1500, 1000, off, none_goes, "one was to go") && checked == 1);
}
