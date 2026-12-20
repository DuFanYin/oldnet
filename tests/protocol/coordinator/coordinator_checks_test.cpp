// Tests of a coordinator's invariants (protocol/coordinator/coordinator_checks.h).
#include "tests/protocol/harness.h"
#include "protocol/coordinator/coordinator_checks.h"

using namespace protocol;

// Each invariant broken once, on progress no event makes; and a coordinator that started anew is not held to the one
// before it.
TEST(coordinator_checks)
{
	const uint64_t a1 = make_attempt(1, -1), a2 = make_attempt(2, 4);
	auto says = [](const std::vector<std::string> &bad, const std::string &what) {
		return bad.size() == 1 && bad[0].find(what) != std::string::npos;
	};
	{	// as events make it: no line
		CoordinatorChecks k;
		CHECK(k.check(7, CoordinatorObservation{ 5, a1, -1, -1, false, false }).empty());
		CHECK(k.check(7, CoordinatorObservation{ 5, a1, 2, 3, false, false }).empty());
		CHECK(k.check(7, CoordinatorObservation{ 5, a2, 4, 4, false, false }).empty());	// recomputed from step 4
		CHECK(k.check(7, CoordinatorObservation{ 5, a2, 4, 9, true, true }).empty());
	}
	{	// the last stage's step before the attempt's start
		CoordinatorChecks k;
		CHECK(says(k.check(7, CoordinatorObservation{ 5, a2, 4, 3, false, false }), "before attempt 2's start 4"));
	}
	{	// said it is done, and is not
		CoordinatorChecks k;
		CHECK(says(k.check(7, CoordinatorObservation{ 5, a1, -1, 3, false, true }), "said it has every token"));
	}
	{	// what only rises, gone down
		CoordinatorChecks k;
		CHECK(k.check(7, CoordinatorObservation{ 5, a2, 4, 6, false, false }).empty());
		CHECK(says(k.check(7, CoordinatorObservation{ 5, a1, 4, 6, false, false }), "attempt 1 after 2"));
		CHECK(says(k.check(7, CoordinatorObservation{ 5, a1, 2, 6, false, false }), "completed checkpoint 2 after 4"));
		CHECK(says(k.check(7, CoordinatorObservation{ 5, a1, 2, 5, false, false }), "the last stage's step 5 after 6 in attempt 1"));
		// another coordinator of the request (another start): not held to the one before
		CHECK(k.check(7, CoordinatorObservation{ 9, a1, -1, -1, false, false }).empty());
	}
}
