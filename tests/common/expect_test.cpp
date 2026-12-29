// Tests of the preconditions that the code checks (common/expect.h).
#include "common/expect.h"

#include <unistd.h>

#include "tests/aborts.h"
#include "tests/check.h"

using namespace common;

TEST(expect_ends_the_process_when_the_condition_does_not_hold)
{
	CHECK(!tests::aborts([] { expect(getpid() > 0); }));
	CHECK(tests::aborts([] { expect(getpid() < 0); }));
}

TEST(what_throws_is_not_ended_by_abort)
{
	CHECK(!tests::aborts([] { throw 1; }));
}
