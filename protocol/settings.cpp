#include "protocol/settings.h"

#include <climits>
#include <cmath>
#include <cstdlib>

namespace protocol {

bool set_setting(Settings &s, const std::string &name, const std::string &value)
{
	char *end = nullptr;
	const double v = strtod(value.c_str(), &end);
	const bool num = !value.empty() && *end == 0;
	const bool b = value == "1" || value == "true" || value == "on";
	const bool sw = b || value == "0" || value == "false" || value == "off";
	struct D {
		const char *n;
		double *p;
	};
	struct I {
		const char *n;
		int *p;
	};
	struct B {
		const char *n;
		bool *p;
	};
	for (const D &d : { D{ "poll_ms", &s.poll_ms }, D{ "quiet_ms", &s.quiet_ms }, D{ "ask_after_ms", &s.ask_after_ms },
			    D{ "gone_ms", &s.gone_ms }, D{ "trip_ms", &s.trip_ms }, D{ "expire_s", &s.expire_s },
			    D{ "slices_save_ms", &s.slices_save_ms }, D{ "trip_mbit", &s.trip_mbit }, D{ "tick_ms", &s.tick_ms },
			    D{ "load_retry_ms", &s.load_retry_ms } })
		if (name == d.n) {
			if (!num)
				return false;
			*d.p = v;
			return true;
		}
	for (const I &d : { I{ "steps_kept", &s.steps_kept }, I{ "steps_in_flight", &s.steps_in_flight },
			    I{ "chunks_kept", &s.chunks_kept }, I{ "chunks_in_flight", &s.chunks_in_flight },
			    I{ "chunk_len", &s.chunk_len }, I{ "early_partials_kb", &s.early_partials_kb }, I{ "pushers", &s.pushers },
			    I{ "slice_pushers", &s.slice_pushers },
			    I{ "relays", &s.relays }, I{ "checkpoint_every", &s.checkpoint_every }, I{ "prompts_at_once", &s.prompts_at_once },
			    I{ "n_ctx", &s.n_ctx }, I{ "backoff_max", &s.backoff_max } })
		if (name == d.n) {
			if (!num || v != std::trunc(v) || v < INT_MIN || v > INT_MAX)
				return false;
			*d.p = (int)v;
			return true;
		}
	for (const B &d : { B{ "state_transfer", &s.state_transfer }, B{ "relay", &s.relay }, B{ "assign_guard", &s.assign_guard },
			    B{ "direct_both_ways", &s.direct_both_ways }, B{ "ask_neighbours", &s.ask_neighbours },
			    B{ "empty_checkpoint", &s.empty_checkpoint }, B{ "any_holder", &s.any_holder },
			    B{ "keep_level_below", &s.keep_level_below }, B{ "stuck_recovers", &s.stuck_recovers },
			    B{ "transfer_values", &s.transfer_values }, B{ "prompt_checkpoints", &s.prompt_checkpoints } })
		if (name == d.n) {
			if (!sw)
				return false;
			*d.p = b;
			return true;
		}
	return false;
}

// any_holder has Recompute count what a node whose state cannot go on would take (stuck_recovers): without it the client
// would count a state no node takes
const char *settings_conflict(const Settings &s)
{
	if (s.any_holder && !s.stuck_recovers)
		return "any_holder needs stuck_recovers";
	return nullptr;
}

}	// namespace protocol
