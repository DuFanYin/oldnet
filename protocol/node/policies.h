// The node's policies (docs/protocol.md, "Making it fast"): the choices the integrated model leaves open, each a named
// question with its setting in Settings, asked by the loop's scheduling and by nothing else. Each answers whether it is
// time (..._due) or whether there is room (..._room; and, of the steps in flight, which token holds a step back). With
// any answer the protocol is right: a policy only makes it faster or slower, so this is where speed meets the core's
// rules, and the core reads none of it. What a policy keeps is its own: the take-over waits, by request (told when a
// request goes, as pushing is); the rest reads the node's requests (policies.cpp tells how each decides).
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>

#include "protocol/io.h"
#include "protocol/link.h"
#include "protocol/msg.h"
#include "protocol/node/delivery/request_delivery.h"
#include "protocol/node/membership/node_context.h"

namespace protocol {

class Policies {
public:
	Policies(const NodeContext &node, const Link &link, const NodeStorage &store, const std::map<uint32_t, RequestDelivery> &requests)
		: node(node), link(link), store(store), requests(requests)
	{
	}

	// ---- When
	// Catching up (Settings::catch_up_hint): a node that could go on from its own KV cache asks for one farther on
	bool catch_up_due(const NodeRequest &c) const;
	// DeclareLost looked for: everyone who can have what the request waits for has had the time to answer
	bool lost_check_due(const RequestDelivery &d) const;
	// TakeOver, once its guard holds (CoordinatorRole::can_take_over), every tick: no coordinator heard of long enough,
	// this node spared from its shard (spare: the core's Assignment::spare, asked only then), and its place in the order
	// waited for. It keeps the time it has waited.
	bool take_over_due(const NodeRequest &c, const std::function<bool()> &spare);

	// Save (Settings::checkpoint_every, prompt_checkpoints): a checkpoint is taken after step i (M: the prompt's steps,
	// last: the request's last step)
	bool checkpoint_due(int32_t i, int32_t M, int32_t last) const;

	// ---- How much
	// Requests in their prompt at once (Settings::prompts_at_once; with it off, nothing is held back): stage 0 may begin
	// c's next step now as far as they go, past step 0 or admitted to it; the request to give back (back) to make room
	// for the earliest one waiting (first), if one is to be (of a node of stage 0, ready). What it reads of each request: through its prompt
	// (finished); some node through step 0 in this attempt (passed); started here, still in its prompt (holds); to be
	// started here (waits); its step 0 may start (admitted)
	bool prompt_room(const NodeRequest &c) const { return c.kv_cache().done() != -1 || node.set.prompts_at_once <= 0 || admitted(c); }
	struct GiveBack {
		uint32_t back, first;
	};
	std::optional<GiveBack> to_give_back() const;
	bool finished(const NodeRequest &c) const;
	bool passed(const NodeRequest &c) const;
	bool holds(const NodeRequest &c) const;
	bool waits(const NodeRequest &c) const;
	bool admitted(const NodeRequest &c) const;
	// The steps in flight (Settings::steps_in_flight, chunks_in_flight): stage 0 begins step i only once the last stage
	// has done step i - steps_in_flight in this attempt. Held back, the step whose token, made in this attempt, says so
	// (nullopt: not held back); computing begins no step it holds back, and waits for that token (Computing::wanted)
	std::optional<int32_t> held_back_by(const NodeRequest &c, int32_t i) const;
	// Partial sums that came before their all-reduce (Settings::early_partials_kb): one, m, is kept while there is room
	bool early_room(const RequestDelivery &d, const Msg &m) const;
	// A checkpoint's copy that came, m: the storage has room for it
	bool copy_room(const Msg &m) const;

	// a request gone from this node: what is kept of it goes; the requests it keeps something of (NodeChecks: each the node's)
	void request_gone(uint32_t request_id) { take_over.erase(request_id); }
	std::set<uint32_t> requests_kept() const
	{
		std::set<uint32_t> out;
		for (const auto &[k, w] : take_over)
			out.insert(k);
		return out;
	}

private:
	// A request's take-over wait: whether this node may take the role over, since when; whether it was silent but
	// not spare
	struct TakeOverWait {
		bool may = false, waited = false;
		uint64_t may_since = 0;
	};

	const NodeContext &node;
	const Link &link;
	const NodeStorage &store;
	const std::map<uint32_t, RequestDelivery> &requests;
	std::map<uint32_t, TakeOverWait> take_over;
};

}	// namespace protocol
