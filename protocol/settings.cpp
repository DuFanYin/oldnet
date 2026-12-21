#include "protocol/settings.h"

#include <algorithm>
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
	for (const D &d : { D{ "poll_ms", &s.poll_ms }, D{ "missing_timeout_ms", &s.missing_timeout_ms }, D{ "ask_after_ms", &s.ask_after_ms },
			    D{ "failure_timeout_ms", &s.failure_timeout_ms }, D{ "trip_ms", &s.trip_ms }, D{ "expire_s", &s.expire_s },
			    D{ "slices_save_ms", &s.slices_save_ms }, D{ "trip_mbit", &s.trip_mbit }, D{ "tick_ms", &s.tick_ms },
			    D{ "load_retry_ms", &s.load_retry_ms } })
		if (name == d.n) {
			if (!num)
				return false;
			*d.p = v;
			return true;
		}
	for (const I &d : { I{ "retention_steps", &s.retention_steps }, I{ "steps_in_flight", &s.steps_in_flight },
			    I{ "retention_chunks", &s.retention_chunks }, I{ "chunks_in_flight", &s.chunks_in_flight },
			    I{ "chunk_len", &s.chunk_len }, I{ "early_partials_kb", &s.early_partials_kb }, I{ "datagram_copies", &s.datagram_copies },
			    I{ "relays", &s.relays }, I{ "checkpoint_every", &s.checkpoint_every }, I{ "prompts_at_once", &s.prompts_at_once },
			    I{ "n_ctx", &s.n_ctx }, I{ "backoff_max", &s.backoff_max } })
		if (name == d.n) {
			if (!num || v != std::trunc(v) || v < INT_MIN || v > INT_MAX || (d.p == &s.n_ctx && v < 1))
				return false;
			*d.p = (int)v;
			return true;
		}
	for (const B &d : { B{ "kv_cache_transfer", &s.kv_cache_transfer }, B{ "relay", &s.relay }, B{ "parity", &s.parity }, B{ "pushing", &s.pushing },
			    B{ "catch_up_hint", &s.catch_up_hint }, B{ "slices", &s.slices },
			    B{ "ask_neighbours", &s.ask_neighbours },
			    B{ "prompt_checkpoints", &s.prompt_checkpoints } })
		if (name == d.n) {
			if (!sw)
				return false;
			*d.p = b;
			return true;
		}
	return false;
}

void derive_times(Settings &set, const device::NetworkSpec &net, int P)
{
	const double span = 2 * net.jitter_ms;
	const double datagram_ms = (double)net.wire_bytes((uint64_t)net.piece_max()) * 8 / (net.up_mbit * 1e3);	// a value's piece
	set.missing_timeout_ms = std::max(Settings{}.missing_timeout_ms, span + (set.pushing ? set.datagram_copies * P : 1) * datagram_ms);
	set.trip_ms = net.delay_ms + span;
	set.trip_mbit = net.up_mbit;
}

}	// namespace protocol
