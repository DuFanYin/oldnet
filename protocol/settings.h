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
	int steps_kept = 16;		// decode steps: a value made is kept until the last stage is this many on
	int steps_in_flight = 16;	// ... stage 0 at most this many steps ahead of the last stage (<= steps_kept)
	int chunks_kept = 16;		// the same for a prompt's chunks, which are also the chunks between its checkpoints
					// (prompt_checkpoints), as checkpoint_every's tokens are kept steps_kept steps (a
					// compute node takes the most up to this that fit its memory, once the chunks in
					// flight are chosen: runtime/node/budget.h)
	int chunks_in_flight = 0;	// ... (0: one a stage of the layout, chunks_in_flight_for: a chunk on every
					// stage keeps a prompt's pipeline full, short only of a chunk's trips between
					// stages when the stages are equally fast; a compute node takes the most up to this
					// that fit its memory: runtime/node/budget.h)
	int chunk_len = 8;		// tokens in a chunk of a prompt (the nodes' memory decides, with chunks_in_flight)
	int early_partials_kb = 1024;		// other shards' partial sums that came before their all-reduce: kept up to this much
	int pushers = 1;		// nodes of a shard that push what they compute (0: nobody pushes)
	int slice_pushers = 2;		// ... a slice of an all-reduce, at least (NodeRequest::pushers_of)
	// an all-reduce goes in slices where they save time: a slice of each partial sum to each shard of the stage,
	// which adds its slice of all and gives the stage that (V_PARTIAL), where a node's all-reduce ends this much
	// sooner than with the partial sums whole: its link's bytes, its core's datagrams, a trip more for the slices'
	// sums (allreduce_ms, allreduce_in_slices; negative: also where they take longer, to test; one no saving
	// reaches: every partial sum whole to the whole stage)
	double slices_save_ms = 0;
	double trip_ms = 20;		// a value a node had none of, pulled this long after it was computed
					// (and after the node began to wait for it): the push did not reach that node (Pushing to the late)
	double expire_s = 600;		// a request no client asked about this long is dropped
	bool state_transfer = true;	// the features that can be switched off
	bool transfer_values = false;	// a whole state given carries the values its giver made and keeps (of
					// its steps up to the state's), which the node that takes it gives as their
					// maker would: a second holder of them (its giver killed, a node that
					// missed them needs nothing computed again: suite's c6). Off, the state
					// alone: they cost up to twice a node's values kept at once, on giver
					// and taker, outside its memory budget (nodes were killed at its limit)
	bool relay = true;
	int relays = 4;			// nodes a question is also sent through, to a node not heard from (a
					// large answer: one, Transport::relay_for)
	bool assign_guard = true;		// Assign's node side: a node checks an assignment before it leaves its shard
					// (false, an experiment: it takes any)
	int checkpoint_every = 16;		// a checkpoint of every shard's state at the prompt's last step
					// and every this many generated tokens after it (0: no checkpoints). At
					// most steps_kept: a shard that loses all its nodes then goes on from a
					// checkpoint instead of recomputing
	bool prompt_checkpoints = true;	// with checkpoints, one in the prompt too, after every chunks_kept
					// chunks: a shard that loses all its nodes in the prompt goes on from it
					// (false: none before the prompt's last step, to show what it buys)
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
	// the checkpoints' rules (docs/protocol.md, "Checkpoints"). False: each left out, to compare:
	// empty_checkpoint (Take and keep): the empty state is a checkpoint every node holds, taken in an attempt from -1
	//   by a node without a state, or with one that cannot go on, ready or loading when it heard of the attempt;
	// any_holder (The holders, Tell the holders): a checkpoint is pulled from, and counted on, any node that holds
	//   it, whatever shard it is on: a node keeps every checkpoint it is sent or pulls, none goes when it leaves a
	//   shard, and the client tells a node without a usable state the holders it counts of its shard's checkpoints (a
	//   holder off the layout is known to the node by that alone); the node takes the farthest it can get (Get), and
	//   Recompute counts what such a node would take. It needs stuck_recovers;
	// keep_level_below (The common checkpoint, Drop): the client tells, with the common checkpoint, the one it told before in
	//   the attempt: the nodes drop what is older than that, and a recomputation starts from no older one;
	// stuck_recovers (Get): a node whose state cannot go on takes a farther state, in the middle of a step too
	bool empty_checkpoint = true, any_holder = true, keep_level_below = true, stuck_recovers = true;
	double trip_mbit = 25;		// a value's bytes at this rate are added to trip_ms
	// the protocol's clock
	double tick_ms = 25;		// the protocol is ticked at least this often
	double load_retry_ms = 5000;	// a node whose home shard could not be loaded loads it again after this long
	int n_ctx = 0;			// positions a node's state holds: a longer request is not taken
					// (0: no limit)

	// a prompt's chunks in flight on a layout of G stages: chunks_in_flight, or with 0 one a stage
	int chunks_in_flight_for(int G) const { return chunks_in_flight > 0 ? chunks_in_flight : G; }
};

// a time of the settings (milliseconds, seconds) on the protocol's clock (nanoseconds)
inline uint64_t ms_ns(double ms) { return (uint64_t)(ms * 1e6); }
inline uint64_t s_ns(double s) { return (uint64_t)(s * 1e9); }

// a setting by its name in Settings (the plan file's "set <name> <value>"); false: no such setting,
// or a value that is not one: a number for a number (whole for a count), 1, true, on, 0, false or off
// for a switch
bool set_setting(Settings &s, const std::string &name, const std::string &value);
// why the settings cannot go together (nullptr: they can): one switch that needs another off
const char *settings_conflict(const Settings &s);

}	// namespace protocol
