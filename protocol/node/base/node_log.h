// What the node tells of itself, for whoever watches it: lines of what it did (NodeLog), and its counts (NodeCounts),
// which the counts lines of the simulation and the runtime say. Neither decides anything.
#pragma once
#include <cstdint>
#include <format>
#include <iterator>
#include <string>

#include "protocol/io.h"
#include "protocol/trace.h"

// What this node measures of itself, for the simulation and the runtime's counts: nothing is decided
// by them. What it sent of values, and how it pulled them (for measuring the settings: the waits, the
// pushing nodes, to the late; bytes are the messages' data); the assignments it took;
// the most it kept (the nodes' memory decides retention_steps and chunk_len). Each is named once, in
// NODE_COUNTS (its type, its name: X(type, name)); each() gives every one with its name. What counts is the
// rule or the node's event that did it (a request's own things count nothing: request_delivery.h).
#define NODE_COUNTS(X) \
	X(uint64_t, pushed) X(uint64_t, pushed_bytes)	/* values and tokens pushed */ \
	/* ... of them by a node that pushes only because what it made was pulled late (Pushing to the late) */ \
	X(uint64_t, pushed_late) X(uint64_t, pushed_late_bytes) \
	/* the times a node or coordinator was shown late (a late pull, on a node that does not push by its records) */ \
	X(uint64_t, shown_late) \
	/* ... pushes to the late to every node that takes the value (most of them pulled late) */ \
	X(uint64_t, pushed_late_all) \
	/* values, tokens, requests given when asked (a value in pieces: once, its bytes those of the pieces given) */ \
	X(uint64_t, answered) X(uint64_t, answered_bytes) \
	X(uint64_t, checkpoints_pushed) X(uint64_t, checkpoints_pushed_bytes)	/* checkpoints sent to the nodes that store */ \
	/* copies pushed to it that this node did not take, no room in its storage (counted by their first piece) */ \
	X(uint64_t, copies_refused) \
	X(uint64_t, checkpoints_answered) X(uint64_t, checkpoints_answered_bytes)	/* ... and given when asked */ \
	X(uint64_t, kv_caches_given) X(uint64_t, kv_caches_given_bytes)	/* KV caches given to a node of the shard */ \
	/* ranges of a shard pulled into its storage, whole; begun again, coming no more of their holder (it failed, was \
	   silent since their pieces were asked, or gave none); read for the nodes that pull them, and the bytes given \
	   (pieces asked again too) */ \
	X(uint64_t, shard_ranges_pulled) X(uint64_t, shard_ranges_dropped) X(uint64_t, shard_ranges_read) X(uint64_t, shard_bytes_given) \
	/* steps' rows of the tables had of another node (this node holds none of them); read for others, and their bytes given */ \
	X(uint64_t, rows_pulled) X(uint64_t, rows_read) X(uint64_t, rows_bytes_given) \
	/* pulls of values by name (one a node sent); of the times it pulled, those at once (pulling.cpp) */ \
	X(uint64_t, pulls) X(uint64_t, pulls_at_once) \
	/* names pulled: an all-reduce's partial sum or sum, what a stage hands on, a token */ \
	X(uint64_t, pulled_partials) X(uint64_t, pulled_inputs) X(uint64_t, pulled_tokens) \
	X(uint64_t, asked)		/* ... of them asked about, none of it in (PullMode::ask, PullMode::say) */ \
	X(uint64_t, asked_say)		/* ... of those, asked only to say (PullMode::say) */ \
	X(uint64_t, pulled_pieces)	/* ... of them whose pieces were pulled from one node (PullMode::all, PullMode::these) */ \
	/* pieces of a value given when pulled by piece (PullMode::these); of a checkpoint or KV cache, asked again by \
	   the taker (lost) */ \
	X(uint64_t, repaired) X(uint64_t, repaired_bytes) \
	X(uint64_t, bulk_asks)		/* asks of a checkpoint's or KV cache's pieces, a window each */ \
	X(uint64_t, partials_whole_bytes)	/* partial sums and sums given whole when pulled (not by piece) */ \
	X(uint64_t, allreduce_in_bytes)	/* bytes of partial sums and sums (or their slices) that came to it */ \
	X(uint64_t, allreduce_sums)	/* all-reduces that came to their sum here */ \
	X(uint64_t, said_no)		/* answers that what was pulled is not here, or not given now */ \
	X(uint64_t, pieces_whole)	/* values put together from pieces */ \
	X(uint64_t, pieces_again) X(uint64_t, pieces_wrong)	/* pieces that came again; that did not fit */ \
	/* pieces that came and were taken (new); that came for a value this node no longer takes (it has it whole, \
	   or its step went) */ \
	X(uint64_t, pieces_taken) X(uint64_t, pieces_not_taken) \
	X(uint64_t, catch_ups)	/* times this node began catching up (catching_up) */ \
	X(uint64_t, promises_fulfilled)	/* nodes told of a value made that they asked about before (promise) */ \
	X(uint64_t, head_rows_computed)	/* the head's rows computed for the last stage, on a node of another stage */ \
	/* values whose missing pieces were pulled by what came after them from the nodes that send them \
	   (Pushes::missed), before the missing timeout */ \
	X(uint64_t, missing_by_order) \
	X(uint64_t, refused) X(uint64_t, moves)	/* assignments not taken, taken */ \
	X(uint64_t, held_most) X(uint64_t, held_most_request)	/* bytes of values kept: all requests, one */ \
	X(uint64_t, held_now)		/* ... at the last measure */ \
	/* requests whose prompt's values it had at once: computing a step of a chunk, or keeping a value of one */ \
	X(int, prompts_held_most) \
	X(uint64_t, told_older)		/* nodes told that their record here is newer than theirs */ \
	X(uint64_t, incarnations_learnt)	/* ... and the times this node learnt so of its own */ \
	/* on stage 0: the most steps a prompt's chunk it began was beyond the last stage's, as it knew of it (at \
	   most chunks_in_flight) */ \
	X(int, chunks_ahead_most)

namespace protocol {

// The node's log (NodeLog): a line of what the node did, with its number, through its network's log (NodeNetwork::log).
class NodeLog {
public:
	NodeLog(int id, NodeNetwork &net) : id(id), net(net) {}
	template <class... Args> void logf(std::format_string<Args...> fmt, Args &&...args)
	{
		std::string line = std::format("node {}: ", id);
		std::format_to(std::back_inserter(line), fmt, std::forward<Args>(args)...);
		net.log(line);
	}
	// a transition's trace line, this node's (trace.h's trace_transition), made only while the network traces
	bool tracing() const { return net.tracing(); }
	void transition(const char *action, uint32_t req, uint64_t attempt) { trace_transition(net, id, action, req, attempt); }
	template <class... Args>
	void transition(const char *action, uint32_t req, uint64_t attempt, std::format_string<Args...> fields, Args &&...args)
	{
		trace_transition(net, id, action, req, attempt, fields, std::forward<Args>(args)...);
	}

private:
	const int id;
	NodeNetwork &net;
};

// The node's counts (NodeCounts): each of NODE_COUNTS, from 0; each() gives every one with its name.
struct NodeCounts {
#define X(t, n) t n = 0;
	NODE_COUNTS(X)
#undef X
	template <class F> void each(F &&f) const
	{
#define X(t, n) f(#n, n);
		NODE_COUNTS(X)
#undef X
	}
};

}	// namespace protocol
