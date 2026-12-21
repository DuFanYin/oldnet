#include "protocol/memory.h"

#include <algorithm>
#include <vector>

#include "protocol/io.h"
#include "protocol/pieces.h"

namespace protocol {

namespace {

// what a value coming in pieces holds besides its bytes, a piece: the piece's vector in IncomingValue::got and malloc's
// header of its bytes (protocol/pieces.h)
constexpr uint64_t piece_held = sizeof(std::vector<char>) + 16;

}	// namespace

RequestValues request_values_most(const Layout &layout, const Link &link, const Settings &s, const ValueBytes &b)
{
	const uint64_t C = (uint64_t)std::max(s.chunk_len, 1), D = (uint64_t)std::max(link.piece_max(), 1);
	const uint64_t sums = layout.P > 1 ? b.sums : 0, ple = layout.P > 1 ? b.ple_sum : 0, partial = layout.P > 1 ? b.partial_most : 0,
		       hand = b.hand, handoff = layout.P > 1 && layout.G > 1 ? b.handoff : 0;
	auto in_pieces = [D](uint64_t bytes) { return bytes ? bytes + pieces_in(bytes, D) * piece_held : 0; };
	// tokens of the steps kept and in flight: chunks of C tokens (as many in flight as the layout's stages, unless set),
	// generated steps of one
	const uint64_t kept = (uint64_t)s.retention_chunks * C + (uint64_t)s.retention_steps,
		       flight = std::max((uint64_t)s.chunks_in_flight_for(layout.G) * C, (uint64_t)s.steps_in_flight);
	RequestValues v;
	v.kept_layer = kept * sums;
	v.kept_ple = kept * ple;
	// what it hands on, and the handoff twice: on a stage between two others its own partial sum of it (kept, as it
	// never holds its sum) and the stage before's sum, which it makes for its last layer's experts' sum (each layer's
	// sums are counted)
	v.kept = kept * (hand + 2 * handoff);
	v.flight_layer = flight * sums;
	v.flight_ple = flight * ple;
	// what it made, and its input from the stage before as it comes in pieces; the other P - 1 shards' partial
	// sums of the all-reduce under way (or the stage before's P of its handoff) and those kept ahead of theirs
	// (early_partials_kb), in pieces; its own partial sum, kept with the sum until the next all-reduce's; and a value put
	// together from its pieces, whole beside them (IncomingValue::whole: at most a chunk's input)
	v.flight = flight * hand + in_pieces(flight * hand);
	if (layout.P > 1)
		v.flight += (uint64_t)(handoff ? layout.P : layout.P - 1) * in_pieces(C * partial) + in_pieces((uint64_t)s.early_partials_kb * 1024) +
			    C * partial;
	v.flight += C * hand;
	return v;
}

uint64_t checkpoints_held_most(const Layout &layout, uint64_t most)
{
	return checkpoints_unwritten_max(layout.store, most) + (2 + checkpoints_given_most) * most;
}

}	// namespace protocol
