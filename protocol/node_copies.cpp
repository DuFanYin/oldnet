// A shard's checkpoints kept off it (Settings::checkpoint_copies): a node whose storage the layout has hold a shard's
// weights, and that is not on that shard, keeps the shard's checkpoints too. They are the nodes the coordinator gives the
// shard to once its own are gone (Node::assign), so the attempt's start is in their storage already; and a new attempt
// starts from the completed checkpoint, not from the request's first step, though every node of a shard is lost at once.
// It asks for them itself, of the nodes whose record says their storage holds them, one at a time; what comes is stored
// as any snapshot is (Node::store_snapshots), and from then on its record says so, and it gives it to who asks. The
// coordinator completes a checkpoint only once such a copy of every shard is stored (View::advance).
#include <algorithm>

#include "protocol/node.h"

namespace protocol {

bool Node::keeps_copies_of(int32_t q) const
{
	return switches.checkpoint_copies && (role_ || q != shard_) && id < (int)layout.stores.size() && layout.stores[(size_t)id].count(q) > 0;
	return terms.checkpoint_copies && layout.keeps_copies(id, role_.has_value(), res.shard, q);
}

// the checkpoint steps it keeps a copy of: the completed one, from which a new attempt starts; and the latest one the low
// watermark is past (every shard has made it), the next to be completed
std::vector<int32_t> Node::copied_steps(const Lane &l) const
{
	std::vector<int32_t> out;
	const Told &t = l.told;
	if (!l.run || !l.run->req || l.terms.checkpoint_every <= 0)
		return out;
	if (t.completed >= 0)
		out.push_back(t.completed);
	const int32_t first = l.run->steps.M() - 1;	// the first checkpoint step: the prompt's last
	if (t.watermark < first)
		return out;
	if (const int32_t c = t.watermark - (t.watermark - first) % l.terms.checkpoint_every; c > t.completed && checkpoint_step(l.run->steps, l.terms.checkpoint_every, c))
		out.push_back(c);
	return out;
}

// the first of them its storage has not been given; none while it holds one that waits for its storage (one at a time, in
// its memory too)
void Node::want_copies(const Lane &l, std::vector<Want> &out) const
{
	if (!switches.checkpoint_copies || id >= (int)layout.stores.size())
		return;
	for (int32_t q : layout.stores[(size_t)id])
		if (keeps_copies_of(q))
			for (int32_t c : copied_steps(l)) {
				if (stores(l, q, c) || cps.puts(CheckpointId{ l.k, l.told.admission, q, c }))
					continue;
				if (!snapshot_held(l, q, c))
					out.push_back(Want{ snapshot_name(l.told.request(), q, c, -1) });
				return;
			}
}

}	// namespace protocol
