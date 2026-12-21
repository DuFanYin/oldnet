// The protocol's settings (Settings): the times, sizes and switches every node and coordinator of a run goes by,
// each set by its name (the plan file's "set" lines, simulate's --set).
#pragma once
#include <cstdint>
#include <string>

#include "device/network.h"

namespace protocol {

// Where each default comes from (derived as a run starts, chosen and why, or not yet derived): docs/protocol.md, "Settings".
struct Settings {
	// The times and sizes the protocol goes by
	double tick_ms = 25;		// the protocol is ticked at least this often
	double poll_ms = 1000;		// the poll period: a node retells its news and asks of the silent it relies on; a
					// coordinator polls
	double failure_timeout_ms = 4000;	// asked and not heard of this long: failed. The one time that judges a fault
	int backoff_max = 16;		// a failed node is polled every 2, 4, 8 ... periods up to this (0: every period)
	double expire_s = 600;		// a request no coordinator asked about this long is dropped
	double load_retry_ms = 5000;	// a node whose home shard could not be loaded loads it again after this long
	double missing_timeout_ms = 20;	// the missing timeout: nothing more of a value came this long, its rest is pulled (Pull);
					// the nodes that make a value make it within this of each other (derive_times)
	double trip_ms = 20;		// a message from one node to another has come by then (one way, at the latest); an
					// answer of a node none of whose answers has been timed yet, by twice it (a round trip)
	double ask_after_ms = 500;	// a stage's input not begun to come and not known to be made is asked about after this long
	int retention_steps = 16;	// decode steps a value is kept, counted by every shard's progress (retention)
	int steps_in_flight = 16;	// stage 0 at most this many decode steps ahead of the last stage (<= retention_steps)
	int retention_chunks = 16;	// a prompt's chunks a value is kept (a compute node takes at most what fits its memory)
	int chunks_in_flight = 0;	// stage 0 at most this many chunks ahead (0: one a stage of the layout, chunks_in_flight_for;
					// at most what fits a node's memory)
	int chunk_len = 8;		// tokens in a chunk of a prompt (the nodes' memory decides, with chunks_in_flight)
	int prompts_at_once = 1;	// requests a node of stage 0 has in their prompt at once (0: no limit)
	int n_ctx = 2048;		// positions a node's KV cache holds, at least 1: a longer request is not taken
	int checkpoint_every = 16;	// a checkpoint of every shard's KV cache at the prompt's last step and every this many
					// generated tokens after it (0: no checkpoints)

	// What only saves time (docs/protocol.md): each switched off, the run is only slower (ctest's simulation-all-off
	// switches every one off), and the times and sizes they go by
	bool pushing = true;		// a node pushes what it computes to its takers (false: every value pulled)
	int datagram_copies = 2;	// a value of one datagram is pushed to a node this many times, from as many nodes as
					// can (pushing_nodes.h)
	double trip_mbit = 25;		// a value a node had none of is pulled trip_ms after it was computed, and its bytes at
					// this rate later (Pushing to the late)
	bool slices = true;		// an all-reduce in slices where that ends it sooner (false: every partial sum whole)
	// an all-reduce goes in slices (v_partial) where that ends it at least this much sooner (AllreduceForms;
	// negative: also where it is slower)
	double slices_save_ms = 0;
	bool parity = true;		// a value in pieces pushed to a node is followed by its parity
	// how the values go, as the network's cost rule takes it (device/network.h)
	device::Delivery delivery() const { return { datagram_copies, parity, slices, slices_save_ms }; }
	int early_partials_kb = 1024;	// other shards' partial sums that came before their all-reduce: kept up to this much
	bool kv_cache_transfer = true;	// a node takes a farther KV cache of its shard from a node of it
	bool relay = true;		// a question to a node not heard from also goes through other nodes
	int relays = 4;			// ... this many of them (Transport::relay_for)
	bool catch_up_hint = true;	// a node behind a node of its shard for a poll period asks for that one's KV cache
					// (its own gone on by no step meanwhile)
	bool ask_neighbours = true;	// the coordinator asks a node's neighbours of it before it takes the node to have failed

	// Kept for the measurement of what it saves
	bool prompt_checkpoints = true;	// with checkpoints, one in the prompt too, every checkpoint_every chunks

	// a prompt's chunks in flight on a layout of G stages: chunks_in_flight, or with 0 one a stage
	int chunks_in_flight_for(int G) const { return chunks_in_flight > 0 ? chunks_in_flight : G; }
	// the steps stage 0 may be ahead of the last stage at step i (M: the prompt's steps; G: the stages): chunks in the
	// prompt, decode steps after it
	int in_flight_at(int32_t i, int32_t M, int G) const { return i < M ? chunks_in_flight_for(G) : steps_in_flight; }
	// the retention of a value of step `step`, of T tokens: the steps every shard's progress must be past it before it goes, a
	// prompt's chunk retention_chunks, the rest retention_steps (M: the prompt's steps; not known, -1: by its tokens)
	int retention_of(int32_t step, int T, int32_t M) const { return (M >= 0 ? step < M : T > 1) ? retention_chunks : retention_steps; }
};

// The times the protocol waits by that follow from the network's facts (net: the link's, protocol/link.h), the layout (P
// shards a stage) and how pushing sends, set in the run's settings before what the run says of them is applied (a run's
// plan, the simulation's options):
//   missing_timeout_ms  nothing more of a value came this long, its rest is pulled; the nodes that make a value are
//                       waited for as long (the one that pushes it sends more, and makes it later): its default, as
//                       measured, or what the network puts between two of one value's pieces to one taker where that
//                       is more: the jitter's span (0 to twice its mean) and the most datagrams a node's run puts
//                       between them (Pushing::send_in_turn: a partial sum's slices to the other ranks, each of one
//                       datagram datagram_copies times; with pushing off, a value comes in one node's answer, a
//                       datagram after another), each, its header too, at the link's rate up
//   trip_ms             a message has come by then: one way and the jitter's span
//   trip_mbit           a value pushed, its bytes after trip_ms (to the late): at the link's rate up
void derive_times(Settings &set, const device::NetworkSpec &net, int P);

// a time of the settings (milliseconds, seconds) on the protocol's clock (nanoseconds)
inline uint64_t ms_ns(double ms) { return (uint64_t)(ms * 1e6); }
inline uint64_t s_ns(double s) { return (uint64_t)(s * 1e9); }

// a setting by its name in Settings (the plan file's "set <name> <value>"); false: no such setting,
// or a value that is not one: a number for a number (whole for a count), 1, true, on, 0, false or off
// for a switch
bool set_setting(Settings &s, const std::string &name, const std::string &value);

}	// namespace protocol
