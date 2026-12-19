// A checkpoint's copies to the storage locations off its shard (checkpoint_copies.h).
#include "protocol/node/delivery/checkpoint_copies.h"

#include <algorithm>
#include <memory>
#include <set>


namespace protocol {

// The storage locations off this node's shard that it sends its shard's checkpoints' copies to: the shard's nodes that
// are ready and alive, this one among them, share them out, each by its place among them by number taking those at the
// places with that remainder among the locations by number (with k nodes a shard and c locations a shard each, the
// c - 1 other locations' k nodes each: c - 1 a node). A node that fails no longer counts once it is silent, and its
// locations are another's then. The integrated model's Save, so whatever pushing does.
std::vector<int> CheckpointCopies::share() const
{
	if (!node.ready || node.shard < 0)
		return {};
	const uint64_t now = node.now();
	int at = 0, n = 1;	// this node's place, of how many
	for (int y : node.directory.ready_on(node.shard))
		if (node.contacts.alive(y, now)) {
			at += y < node.id;
			n++;
		}
	std::vector<int> locations = node.directory.storage_locations_off(node.shard), out;
	std::sort(locations.begin(), locations.end());
	for (size_t k = (size_t)at; k < locations.size(); k += (size_t)n)
		out.push_back(locations[k]);
	return out;
}

// A checkpoint's copies go to the storage locations off its shard, from the shard's nodes (share), so that one whole
// copy is out of the shard as soon as its links allow. Its link serves the copies in the order begun, behind
// everything else it sends (Uplink::add). A copy begins once none in flight has pieces waiting here: of the checkpoint
// chosen (CheckpointReplication::next, choose), to the storage location next in its round, while this node holds the
// bytes of at most two checkpoints for its copies (CheckpointReplication::copy_begins), its bytes read again if they
// are no longer here; the storage location takes it if its storage has room (Node::copy_room). A copy ends as
// CheckpointReplication::review says. Called each tick and whenever the link is free, so a node that comes to send them
// sends those it holds.
void CheckpointCopies::send(NodeRequest &c)
{
	const uint64_t now = node.now();
	const CheckpointRetention kept = checkpoint_retention(c);
	const CheckpointReplication::Reviewed r =
		c.replication.review(c.id, node.shard, kept, now, ms_ns(node.set.failure_timeout_ms), transport.up, checkpoints);
	for (const BulkId &g : r.ended)
		transport.up.push_ended(g);
	if (!r.room)
		return;
	std::vector<int> to = share();
	if (to.empty())
		return;
	const int32_t t = c.replication.next(kept, c.kv_cache, c.peers.last_stage_progress(c.attempt), checkpoints.of(c.id), c.shape.M(), node);
	c.replication.choose(t, kept, std::move(to));
	if (c.replication.push_left().empty())
		return;
	const ValueName n{ v_checkpoint, 0, node.shard, c.replication.push() };
	// the checkpoints whose bytes it holds for its copies: given lately (kept as StoredCheckpoints::expire keeps them),
	// or being read for one
	std::set<int32_t> held = transport.up.checkpoints_given(c.id, node.shard, now, ms_ns(node.set.ask_after_ms));
	for (const CheckpointReplication::Copy &p : c.replication.copies())
		if (checkpoints.read_for_copy_to(c.id, node.shard, p.step, p.to))
			held.insert(p.step);
	const int x = c.replication.copy_begins(now, held);
	if (x < 0)
		return;
	transport.up.push_begun({ c.id, n, x });
	counts.checkpoints_pushed++;
	if (auto g = transport.up.bytes(c.id, n)) {
		send_one(c, n, x, *g);
		transport.pace();
	} else
		checkpoints.read_for_copy(c.id, node.shard, n.step, x);
}

// A copy of checkpoint n to storage location x, unasked (In flight: straight, behind the copies begun before it), whether its
// bytes were here or read again
void CheckpointCopies::send_one(const NodeRequest &c, const ValueName &n, int x, const std::vector<char> &data)
{
	const uint64_t now = node.now();
	Msg m = transport.msg(MsgKind::checkpoint, c.id, c.attempt, c.coordinators.age(now));
	encode(m.h, BulkHeader{ n });
	counts.checkpoints_pushed_bytes += transport.send_given({ c.id, n, x }, -1, m.h, data, nullptr);
}

bool CheckpointCopies::hold(const NodeRequest &c, const ValueName &n, const std::vector<char> &data)
{
	if (share().empty())
		return false;
	transport.up.hold_given(c.id, n, std::make_shared<const std::vector<char>>(data));
	return true;
}

void CheckpointCopies::saved(NodeRequest &c, const ValueName &n)
{
	send(c);
	if (!c.replication.copying(n.step))
		transport.up.forget(c.id, n);
}

void CheckpointCopies::shard_left(NodeRequest &c)
{
	for (const auto &p : c.replication.copies())
		transport.up.push_ended({ c.id, ValueName{ v_checkpoint, 0, node.shard, p.step }, p.to });
	c.replication.shard_left();
}

}	// namespace protocol
