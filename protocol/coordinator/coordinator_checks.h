// The coordinator's invariants (CoordinatorChecks): what must hold of a request's coordinator after every event its device
// handles. Whoever drives it checks them (the simulation after each event, beside the nodes' NodeChecks); the coordinator
// knows nothing of them. They read how far it is (CoordinatorObservation) and say what of it does not hold. None decides
// anything.
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "protocol/coordinator/coordinator.h"

namespace protocol {

// What the invariants read of a coordinator: which one (when it started), its attempt, the completed checkpoint, the last
// stage's step as its tokens tell it, and whether it has every token and has said so
struct CoordinatorObservation {
	uint64_t started = 0;
	uint64_t attempt = 0;
	int32_t completed_checkpoint = -1;
	int32_t last_token_step = -1;
	bool done = false, told_done = false;
};
CoordinatorObservation observe(const Coordinator &c);

class CoordinatorChecks {
public:
	// What does not hold of the coordinator of request request_id, as its progress p shows it (observe), one line each
	// (none: everything does). It remembers what it saw before, for what must only rise; a coordinator that started at
	// another time is another one.
	std::vector<std::string> check(uint32_t request_id, const CoordinatorObservation &p);

private:
	std::optional<CoordinatorObservation> seen;
};

}	// namespace protocol
