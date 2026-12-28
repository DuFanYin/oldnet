// Tests of the preconditions that the protocol checks (protocol/base/expect.h), and of the first of them: a name
// gives its stage, its shard or its range only if its kind has one.
#include "protocol/base/expect.h"

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>

#include "protocol/base/names.h"
#include "tests/check.h"

using namespace protocol;

namespace {

// Whether a process that does this is ended by abort. The process is a copy of this one, which says nothing and
// leaves no core.
template <class Action> bool aborts(Action &&action)
{
	const pid_t child = fork();
	if (child == 0) {
		const rlimit no_core{ 0, 0 };
		setrlimit(RLIMIT_CORE, &no_core);
		if (!freopen("/dev/null", "w", stderr))
			_exit(2);
		action();
		_exit(0);
	}
	int status = 0;
	return child > 0 && waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

}  // namespace

TEST(expectation_that_does_not_hold_ends_the_process)
{
	CHECK(!aborts([] { PROTOCOL_EXPECT(getpid() > 0); }));
	CHECK(aborts([] { PROTOCOL_EXPECT(getpid() < 0); }));
}

TEST(name_gives_its_stage_shard_or_range_only_if_its_kind_has_one)
{
	const RequestId request{ 320, 1 };
	CHECK(sum_name(request, 3, 0, 5).stage() == 3 && stage_output_name(request, 2, 5).stage() == 2 &&
		table_rows_name(request, 0, 5).stage() == 0 && tables_name(1, 4).stage() == 1);
	CHECK(partial_sum_name(request, 7, 0, 5).shard() == 7 && weights_name(7, 2).shard() == 7);
	CHECK(weights_name(7, 2).range() == 2 && tables_name(1, 4).range() == 4);
	CHECK(aborts([&] { (void)partial_sum_name(request, 7, 0, 5).stage(); }));
	CHECK(aborts([&] { (void)sum_name(request, 3, 0, 5).shard(); }));
	CHECK(aborts([&] { (void)token_name(request, 5).range(); }) &&
		aborts([&] { (void)request_name(request).stage(); }));
}
