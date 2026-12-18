// The protocol's settings (Settings): the times, sizes and switches every node and client of a run goes by,
// each set by its name (the plan file's "set" lines, simulate's --set).
#pragma once
#include <cstdint>
#include <string>

namespace protocol {

// The defaults are those measured on 240 compute nodes, each equivalent to a Milk-V Duo 256M
// (docs/results/runtime-240-nodes.md): 224 shards of 200 MiB nodes on 100 Mbit links.
struct Settings {
	double poll_ms = 1000;		// the poll period: a node tells its record, a client polls for records
	double quiet_ms = 20;		// nothing of a value waited for came this long (the link is quiet): what is
					// missing of the values partly in is lost, and pulled (Pull); a value that has not begun to come is
					// asked about only then (a partial sum not known to be made: after this long), and a node pulled
					// from is waited for this long and as long as its last answer took
	double ask_after_ms = 500;	// a stage's input, a token, not begun to come and not known to be made: asked
					// about after this long
	double gone_ms = 4000;		// silent this long: not there. The one time that judges a fault
	int steps_kept = 16;		// decode steps (the window): a value made is kept until every shard's front is this
					// many on
	int steps_in_flight = 16;	// ... stage 0 at most this many steps ahead of the last stage (<= steps_kept)
	int chunks_kept = 16;		// the same for a prompt's chunks (a compute node takes the most up to this that fit
					// its memory, once the chunks in flight are chosen: layout/node_budget.h)
	int chunks_in_flight = 0;	// ... (0: one a stage of the layout, chunks_in_flight_for: a chunk on every
					// stage keeps a prompt's pipeline full, short only of a chunk's trips between
					// stages when the stages are equally fast; a compute node takes the most up to this
					// that fit its memory: layout/node_budget.h)
	int chunk_len = 8;		// tokens in a chunk of a prompt (the nodes' memory decides, with chunks_in_flight)
	int early_partials_kb = 1024;		// other shards' partial sums that came before their all-reduce: kept up to this much
	int pushers = 1;		// nodes of a shard that push what they compute (0: nobody pushes)
	int slice_pushers = 2;		// ... a slice of an all-reduce, at least (pushers_of, pushers.h)
	// an all-reduce goes in slices where they save time: a slice of each partial sum to each shard of the stage,
	// which adds its slice of all and gives the stage that (V_PARTIAL), where a node's all-reduce ends this much
	// sooner than with the partial sums whole: its link's bytes, its core's datagrams, a trip more for the slices'
	// sums (allreduce_ms, allreduce_in_slices; negative: also where they take longer, to test; one no saving
	// reaches: every partial sum whole to the whole stage)
	double slices_save_ms = 0;
	bool slices = true;		// ... (false: every partial sum whole, the slices' saving whatever it is)
	double trip_ms = 20;		// a value a node had none of, pulled this long after it was computed
					// (and after the node began to wait for it): the push did not reach that node (Pushing to the late)
	double expire_s = 600;		// a request no client asked about this long is dropped
	bool state_transfer = true;	// the features that can be switched off
	bool relay = true;
	bool parity = true;		// a value in pieces pushed to a node nobody else pushes it to is followed by
					// its parity (Pushing::with_parity; false: never, a lost piece pulled)
	bool catch_up_hint = true;	// a node that has waited a poll period while a node of its shard is farther on
					// asks for that one's whole state (StateTransfer::lags; false: only a node whose
					// state cannot go on asks)
	int relays = 4;			// nodes a question is also sent through, to a node not heard from (a
					// large answer: one, Transport::relay_for)
	bool assign_guard = true;		// Assign's node side: a node checks an assignment before it leaves its shard
					// (false, an experiment: it takes any)
	int checkpoint_every = 16;		// a checkpoint of every shard's state at the prompt's last step
					// and every this many generated tokens after it (0: no checkpoints): a
					// recomputation starts from the latest every shard has
	bool prompt_checkpoints = true;	// with checkpoints, one in the prompt too, after every checkpoint_every
					// chunks (false: none before the prompt's last step, to show what it buys)
	int prompts_at_once = 1;			// requests a node of stage 0 has in their prompt at once
					// (prompt_admission.cpp; 0: no limit)
	// a node reaches another directly only if it heard it directly and the other said lately that it heard this
	// node (direct_both_ways; false: whenever it heard it directly, to compare)
	bool direct_both_ways = true;
	// the client (docs/protocol.md) asks a node's neighbours of it before it takes the node to be gone (its
	// questions go through those first, as a node's go through those known to hear the one asked; false: left
	// out, to compare)
	bool ask_neighbours = true;
	// a node gone is polled every 2, 4, 8 ... periods up to backoff_max (0: every period), and every period while
	// a pending decision rests on it: 16 at most finds a node that comes back within 16 periods, about as long as
	// it takes to load its home shard before it can do anything (Stay on one shard)
	int backoff_max = 16;
	double trip_mbit = 25;		// a value's bytes at this rate are added to trip_ms
	// the protocol's clock
	double tick_ms = 25;		// the protocol is ticked at least this often
	double load_retry_ms = 5000;	// a node whose home shard could not be loaded loads it again after this long
	int n_ctx = 0;			// positions a node's state holds: a longer request is not taken
					// (0: no limit)

	// a prompt's chunks in flight on a layout of G stages: chunks_in_flight, or with 0 one a stage
	int chunks_in_flight_for(int G) const { return chunks_in_flight > 0 ? chunks_in_flight : G; }
	// the window of a value of step `step`, of T tokens: the steps every shard's front must be past it before it goes, a
	// prompt's chunk chunks_kept, the rest steps_kept (M: the prompt's steps; not known, -1: by its tokens)
	int kept_of(int32_t step, int T, int32_t M) const { return (M >= 0 ? step < M : T > 1) ? chunks_kept : steps_kept; }
};

// a time of the settings (milliseconds, seconds) on the protocol's clock (nanoseconds)
inline uint64_t ms_ns(double ms) { return (uint64_t)(ms * 1e6); }
inline uint64_t s_ns(double s) { return (uint64_t)(s * 1e9); }

// a setting by its name in Settings (the plan file's "set <name> <value>"); false: no such setting,
// or a value that is not one: a number for a number (whole for a count), 1, true, on, 0, false or off
// for a switch
bool set_setting(Settings &s, const std::string &name, const std::string &value);

}	// namespace protocol
