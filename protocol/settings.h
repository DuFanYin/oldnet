// The protocol's settings (Settings): the times, sizes and switches every node and client of a run goes by,
// each set by its name (the plan file's "set" lines, simulate's --set).
#pragma once
#include <cstdint>
#include <string>

// The defaults are those measured on 240 compute nodes, each equivalent to a Milk-V Duo 256M
// (docs/results/runtime-240-nodes.md): 224 shards of 200 MiB nodes on 100 Mbit links.
struct Settings {
	double poll_ms = 1000;		// the poll period: a node tells its record, a client polls for records
	double quiet_ms = 20;		// nothing of a value waited for came this long (the link is quiet): what is
					// missing of the values partly in is lost, and pulled (R4); a value that has
					// not begun to come is asked about only then (a partial sum not known to be
					// made: after this long), and a node pulled from is waited for this long and
					// as long as its last answer took
	double wait_in_ms = 500;	// a stage's input, a token, not begun to come and not known to be made: asked
					// about after this long
	double gone_ms = 4000;		// silent this long: not there. The one time that judges a fault
	int steps_kept = 16;		// decode steps: a value made is kept until the last stage is this many on
	int steps_in_flight = 16;	// ... stage 0 at most this many steps ahead of the last stage (<= steps_kept)
	int chunks_kept = 16;		// the same for a prompt's chunks, which are also the chunks between its checkpoints
					// (prompt_checkpoints), as checkpoint_every's tokens are kept steps_kept steps (a
					// compute node takes the most up to this that fit its memory, once the chunks in
					// flight are chosen: runtime/budget.h)
	int chunks_in_flight = 14;	// ... (one in flight for each of 224 shards' 14 stages; a compute node takes
					// the most up to this that fit its memory: runtime/budget.h)
	int chunk_len = 8;		// tokens in a chunk of a prompt (the nodes' memory decides, with chunks_in_flight)
	int ahead_kb = 1024;		// other shards' partial sums that came before their all-reduce: kept up to this much
	int pushers = 1;		// nodes of a shard that push what they compute (0: nobody pushes; a slice of an
					// all-reduce two at least: NodeProtocol::pushers_of)
	bool allreduce_scatter = true;	// an all-reduce goes in slices where they save time: a slice of each partial
					// sum to each shard of the stage, which adds its slice of all and gives the stage
					// that (V_PARTIAL; false: each partial sum whole to the whole stage, to compare)
	double scatter_ms = 1;		// ... where they take a node's busiest link this much less time than the partial
					// sums whole, at its link (Link::mbit): the trip the slices' sums take after
					// the slices, and their adding (allreduce_in_slices; negative: also where they take
					// longer, to test)
	double trip_ms = 20;		// rule L: a value a node had none of, pulled this long after it was computed
					// (and after the node began to wait for it): the push did not reach that node
	double expire_s = 600;		// a request no client asked about this long is dropped
	bool state_transfer = true;	// the features that can be switched off
	bool transfer_values = true;	// a whole state given carries the values its giver made and keeps (of
					// its steps up to the state's), which the node that takes it gives as their
					// maker would (false: the state alone, to compare)
	bool relay = true;
	int relays = 4;			// nodes a question is also sent through, to a node not heard from (a
					// large answer: one, NodeProtocol::relay_for)
	bool guard = true;		// R9's node side: a node checks an assignment before it leaves its shard
					// (false, an experiment: it takes any)
	bool keep_far = true;		// the node that stays on a shard: the one farthest on (false, an
					// experiment: the lowest-numbered one whose record says usable)
	int checkpoint_every = 16;		// a checkpoint of every shard's state at the prompt's last step
					// and every this many generated tokens after it (0: no checkpoints). At
					// most steps_kept: a shard that loses all its nodes then goes on from a
					// checkpoint instead of recomputing
	bool prompt_checkpoints = true;	// D1: with checkpoints, one in the prompt too, after every chunks_kept
					// chunks: a shard that loses all its nodes in the prompt goes on from it
					// (false: none before the prompt's last step, to show what it buys)
	int n_pre = 1;			// requests a node of stage 0 has in their prompt at once
					// (admit.cpp; 0: no limit)
	// a value is pushed only to nodes still there; a node reaches another directly only if it heard it
	// directly (relay_heard: and the other said lately that it heard this node), and asks one that is gone
	// through others only every few periods (false: each left out, to compare)
	bool push_there = true, relay_direct = true, relay_heard = true;
	// a value pushed to a node no other node pushes it to goes with its parity (its one datagram again, if it has one;
	// of its pieces, one datagram more that puts any one lost together: parity_of), after all else of the push:
	// nothing after its last piece shows that it was lost, which would be found only once the link is quiet, and a
	// piece lost costs a pull and its answer (NodeProtocol::parity_to; false: each piece once, to compare)
	bool push_parity = true;
	// the client (docs/protocol.md): it asks a node's neighbours of it before it takes the node to be gone
	// (ask_neighbours: its questions go through those first, as a node's go through those known to hear the one
	// asked); a recomputation does not start from a checkpoint found at a dead end until
	// a new holder says it has it (dead_starts); a shard without a usable state has it recompute only when a
	// step still to be made needs the shard (needed_only); it recomputes while a shard's new node loads
	// (recompute_loading: with empty_checkpoint and holders_give, which say of a shard without a ready node whether
	// a node of it would take a state; without them it waits for every shard to have a ready node). False: each
	// left out, to compare
	bool ask_neighbours = true, dead_starts = true, needed_only = true, recompute_loading = true;
	// a decision that depends on a quiet node (not heard of for two poll periods) waits until it is heard of
	// again or gone (quiet_waits); a node gone is polled every 2, 4, 8 ... periods up to backoff_max (0: every
	// period), and every period while a pending decision rests on it: 16 at most finds a node that comes back
	// within 16 periods, about as long as it takes to load its home shard before it can do anything (R1)
	bool quiet_waits = true;
	int backoff_max = 16;
	// the checkpoints' rules (docs/protocol.md, Checkpoints). False: each left out, to compare:
	// empty_checkpoint (C1): the empty state is a checkpoint every node holds, taken in an attempt from -1 by a node
	//   without a state, or with one that cannot go on, ready or loading when it heard of the attempt;
	// holders_give (D2, C2): a checkpoint is pulled from, and counted on, any node that holds it, whatever shard it
	//   is on: a node keeps every checkpoint it is sent or pulls, none goes when it leaves a shard, and the client
	//   tells a node without a usable state the holders it counts of its shard's checkpoints (a holder off the
	//   layout is known to the node by that alone); the node takes the farthest it can get (C6), and R10 counts what
	//   such a node would take. It needs stuck_takes;
	// said_written (C3): a node says which of its checkpoints its storage has written, and only those make the
	//   common checkpoint and a recomputation's start;
	// two_levels (C3, C4): the client tells, with the common checkpoint, the one it told before in the attempt: the
	//   nodes drop what is older than that, and a recomputation starts from no older one;
	// stuck_takes (C6): a node whose state cannot go on takes a farther state, in the middle of a step too;
	// dead_ends (C5): a checkpoint every holder the client told a node of has not is not counted again until
	//   another holder says it has it
	bool empty_checkpoint = true, holders_give = true, said_written = true, two_levels = true,
	     stuck_takes = true, dead_ends = true;
	double trip_mbit = 25;		// L: a value's bytes at this rate are added to trip_ms
	// the protocol's clock
	double tick_ms = 25;		// the protocol is ticked at least this often
	double load_retry_ms = 5000;	// R1: a node whose home shard could not be loaded loads it again after this long
	int ctx = 0;			// positions a node's state holds: a longer request is not taken
					// (0: no limit)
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
