// What a request's run in a lane takes of others and gives them: the run as the owner of its values (Owner), with what
// is kept of its asks from one settling to the next. Made with the run and let go of with it, as the run is. Here the
// lane, which reads nothing of what its node asks or gives, meets the exchange, which knows no lane: what the lane
// needs is said by name, and what the lane is given of the node besides (Outside) is made here, of the node's place and
// of what others ask of the run.
#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "protocol/evidence/peers.h"
#include "protocol/exchange/owner.h"
#include "protocol/exchange/sources.h"
#include "protocol/serving/run.h"

namespace protocol {

struct RunExchange final : Owner {
	// self: what the node says of itself, as of its last settle
	RunExchange(Lane &lane, const Peers &peers, const Self &self) : Owner(true), lane(lane), peers(peers), self(self) {}
	Lane &lane;
	const Peers &peers;
	const Self &self;

	Reading reading() const override { return Reading{ lane.k, &lane.told, lane.terms.retention_steps }; }
	uint64_t held_bytes() const override { return lane.run->values.bytes() + lane.run->snapshots.bytes() + in.held_bytes(); }
	bool holds(const Name &n) const override { return lane.held(n) != nullptr || lane.of_log(n); }	// (... or it reads it of its log)
	bool in_log(const Name &n) const override { return lane.host.logs.holder(n) != nullptr; }
	std::vector<Need> needs(const Here &h) const override { return lane.needs(outside(h)); }
	std::optional<Name> named(const Need &g, const Here &h) const override;
	std::vector<Name> made_of(const Name &job) const override;
	bool sliced(int sg, uint8_t j, int32_t i) const override { return lane.sliced(sg, j, i); }
	bool makes_on_demand(const Name &n) const override;
	Values::Bytes to_give(const Name &n) const override;	// its bytes, shared; a slice it does not hold, cut of the whole
	void asked(const Name &n, uint64_t now, bool) override { lane.run->holding(n).asked(n, now); }
	bool will_have(const Name &n) const override;
	Give::WillHave will_have_by() const override;
	void make();	// what it was asked to make for others and can: begun
	// ... and made, or not: the compute side's answer and the storage's, of the run as it is still (who gives them
	// judges that)
	void head_made(int32_t step, std::vector<char> &&argmax, uint64_t now);
	void rows_read(int g, int32_t step, bool ok, std::vector<char> &&data, uint64_t now);
	void checkpoint_read(const CheckpointId &c, bool ok, std::vector<char> &&data);
	std::string waits(uint64_t now) const override;	// its KV cache and step, what it asks and of whom

	// What the lane is given of the node, as things are now: the time, the role, whether the node is to leave its
	// shard; of what others ask of the run, what the run itself goes by
	Outside outside(const Here &h) const;

	// ---- what is kept of its asks
	// What the run wants (Sources::wants_kept), its needs laid out anew when the lane's own state or the process's is
	// other than they were laid out by (Key)
	const std::vector<Want> &wants(const Sources &src, const std::vector<Peers::Changed> &heard, const std::vector<int32_t> &spoke, bool &same) override;
	uint64_t stopped_at() const override { return lane.run->work.kv.stopped_at; }
	// a piece of one of its request's values it does not hold; of a snapshot of its shard: how many bytes one is
	bool takes(const Name &n) const override { return n.request && lane.run && lane.told.request() == n.request && !lane.held(n); }
	void put(const Name &n, std::vector<char> &&bytes) override { lane.put(n, std::move(bytes)); }
	struct Key {
		bool request = false;		// it has the request
		int32_t shard = -1, loaded = -1;
		bool role = false;
		Told told;
		int32_t cache = NONE, step = NONE;	// its KV cache; the step it computes (NONE: none)
		int waiting = -1;			// ... the all-reduce that step waits at (-1: none)
		uint64_t jobs = 0, stored = 0, placed = 0;	// Give::jobs_changed, Checkpoints::changes, Roster::changes
		uint64_t storage = 0;	// Residence::stored_changes: the stages whose tables its storage holds, whose rows it reads when asked (makes_on_demand)
		std::vector<Name> fill;	// Lane::fill: what its stage's log lacks and it asks for
		bool operator==(const Key &) const = default;
	};
	std::optional<Key> key;		// what the needs are laid out by (none: not yet)
	// Sources::log_heard, as the lane fills its log by it: read of every node of its stage once a poll period
	// (Node::hear_stage) and as the node comes onto a shard or the lane is told of another request; between, raised by
	// what a node of the stage is heard to say, and never lowered: at most a poll period it says more than they do,
	// and what is asked by it of a step no node holds is asked for no longer than that
	int32_t log_heard = NONE;
	Wanted wanted;
	// what its asks' candidates are kept by, of the lane's own and the process's; and the count of its changes
	struct AskedBy {
		Told told;
		int32_t shard;
		bool role;
		uint64_t placed;
		bool operator==(const AskedBy &) const = default;
	};
	std::optional<AskedBy> asked_by;	// (Owner::asked_serial counts its changes)

	// It is stuck (LaneRecord::stuck), as of when it last said what it wants: on a shard, it follows the attempt it is
	// told, and of what holds its computation up something is gone (Sources::gone): what its next step begins with;
	// the sum its step waits at, and a part of it; or, with no KV cache, the attempt's start. However far behind the
	// low watermark it is: a node behind replays its log and asks the others' for what a step takes, and is not stuck
	// for it. What is gone is judged by group, kept with the group (Wanted::Routed::gone), and judged again only when
	// what it was judged by changed
	bool stuck(const Sources &src);
	bool stuck_anew(const Sources &src) const;
	bool holds_up(const Need &g) const;
	void judge(const Sources &src, Wanted::Routed &g) const;
	void judge_again(const Sources &src, const std::vector<Peers::Changed> &heard, const std::vector<int32_t> &spoke, const std::vector<Name> &lacked);
	std::optional<Attempt> stuck_in;	// ... the attempt it found itself stuck in (none: it is not)
	bool says_stuck() const { return stuck_in && *stuck_in == lane.run->work.attempt; }

	// The head's part being made for others: the step, and the load epoch it was asked in. Of no KV cache and of no
	// attempt (its input is named by the request and the step alone), so letting go of a KV cache leaves it; of the
	// weights loaded then, so another load ends it with no word (the compute side answers nothing asked before a load)
	struct Heading {
		uint32_t epoch = 0;
		int32_t step = NONE;
	} heading;
};

}	// namespace protocol
