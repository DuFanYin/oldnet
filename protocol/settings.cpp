#include "protocol/settings.h"

#include <climits>
#include <cmath>
#include <cstdlib>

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
	for (const D &d : { D{ "poll_ms", &s.poll_ms }, D{ "quiet_ms", &s.quiet_ms }, D{ "wait_in_ms", &s.wait_in_ms },
			    D{ "gone_ms", &s.gone_ms }, D{ "trip_ms", &s.trip_ms }, D{ "expire_s", &s.expire_s },
			    D{ "scatter_ms", &s.scatter_ms }, D{ "trip_mbit", &s.trip_mbit }, D{ "tick_ms", &s.tick_ms },
			    D{ "load_retry_ms", &s.load_retry_ms } })
		if (name == d.n) {
			if (!num)
				return false;
			*d.p = v;
			return true;
		}
	for (const I &d : { I{ "steps_kept", &s.steps_kept }, I{ "steps_in_flight", &s.steps_in_flight },
			    I{ "chunks_kept", &s.chunks_kept }, I{ "chunks_in_flight", &s.chunks_in_flight },
			    I{ "chunk_len", &s.chunk_len }, I{ "ahead_kb", &s.ahead_kb }, I{ "pushers", &s.pushers },
			    I{ "relays", &s.relays }, I{ "checkpoint_every", &s.checkpoint_every }, I{ "n_pre", &s.n_pre },
			    I{ "ctx", &s.ctx }, I{ "backoff_max", &s.backoff_max } })
		if (name == d.n) {
			if (!num || v != std::trunc(v) || v < INT_MIN || v > INT_MAX)
				return false;
			*d.p = (int)v;
			return true;
		}
	for (const B &d : { B{ "state_transfer", &s.state_transfer }, B{ "relay", &s.relay }, B{ "guard", &s.guard },
			    B{ "keep_far", &s.keep_far }, B{ "push_there", &s.push_there },
			    B{ "push_parity", &s.push_parity }, B{ "relay_direct", &s.relay_direct },
			    B{ "relay_heard", &s.relay_heard }, B{ "ask_neighbours", &s.ask_neighbours },
			    B{ "dead_starts", &s.dead_starts }, B{ "needed_only", &s.needed_only },
			    B{ "recompute_loading", &s.recompute_loading },
			    B{ "quiet_waits", &s.quiet_waits }, B{ "empty_checkpoint", &s.empty_checkpoint },
			    B{ "holders_give", &s.holders_give }, B{ "said_written", &s.said_written },
			    B{ "two_levels", &s.two_levels }, B{ "stuck_takes", &s.stuck_takes }, B{ "dead_ends", &s.dead_ends },
			    B{ "allreduce_scatter", &s.allreduce_scatter }, B{ "transfer_values", &s.transfer_values },
			    B{ "prompt_checkpoints", &s.prompt_checkpoints } })
		if (name == d.n) {
			if (!sw)
				return false;
			*d.p = b;
			return true;
		}
	return false;
}

// holders_give has R10 count what a node whose state cannot go on would take (stuck_takes): without it the client
// would count a state no node takes
const char *settings_conflict(const Settings &s)
{
	if (s.holders_give && !s.stuck_takes)
		return "holders_give needs stuck_takes";
	return nullptr;
}
