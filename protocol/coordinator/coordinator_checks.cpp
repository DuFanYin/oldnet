// The coordinator's invariants (coordinator_checks.h).
#include "protocol/coordinator/coordinator_checks.h"

#include <format>
#include <iterator>

namespace protocol {

CoordinatorObservation observe(const Coordinator &c)
{
	return CoordinatorObservation{ c.started(), c.attempt(), c.completed_checkpoint(), c.last_token_step(), c.done(), c.told_done() };
}

std::vector<std::string> CoordinatorChecks::check(uint32_t request_id, const CoordinatorObservation &p)
{
	std::vector<std::string> bad;
	auto say = [&]<class... A>(std::format_string<A...> fmt, A &&...a) {
		std::string line = std::format("coordinator of request {}: invariant: ", request_id);
		std::format_to(std::back_inserter(line), fmt, std::forward<A>(a)...);
		bad.push_back(line);
	};
	// the last stage's step its tokens tell is of this attempt: from its start on
	if (p.last_token_step < attempt_start(p.attempt))
		say("the last stage's step {} before attempt {}'s start {}", p.last_token_step, attempt_count(p.attempt), attempt_start(p.attempt));
	// it says it has every token only once it has
	if (p.told_done && !p.done)
		say("said it has every token, and has not");
	// only rising: its attempt (Recompute, or one followed), the completed checkpoint (Advance), and in an attempt the
	// last stage's step (CollectToken)
	if (seen && seen->started == p.started) {
		if (p.attempt < seen->attempt)
			say("attempt {} after {}", attempt_count(p.attempt), attempt_count(seen->attempt));
		if (p.completed_checkpoint < seen->completed_checkpoint)
			say("completed checkpoint {} after {}", p.completed_checkpoint, seen->completed_checkpoint);
		if (p.attempt == seen->attempt && p.last_token_step < seen->last_token_step)
			say("the last stage's step {} after {} in attempt {}", p.last_token_step, seen->last_token_step, attempt_count(p.attempt));
	}
	seen = p;
	return bad;
}

}	// namespace protocol
