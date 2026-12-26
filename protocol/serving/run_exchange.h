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
	RunExchange(Lane &lane, const Peers &peers, const Self &self)
		: Owner(Give::Most{ Give::stored_most(lane.host.terms, lane.host.times), Give::to_make_most(lane.host.layout, lane.host.terms) }, true),
		  lane(lane), peers(peers), self(self), said_made((size_t)lane.host.layout.G, EMPTY)
	{
	}
	Lane &lane;
	const Peers &peers;
	const Self &self;

	Reading reading() const override { return Reading{ &lane.told }; }
	uint64_t held_bytes() const override { return lane.run->values.bytes() + in.held_bytes(); }
	// (... or it reads it of its log; the request itself and a token: its header has it)
	bool holds(const Name &n) const override { return lane.held(n) != nullptr || lane.of_log(n) || lane.host.headers.holds(n); }
	bool in_log(const Name &n) const override { return lane.host.logs.holder(n) != nullptr; }
	std::vector<Need> needs(const Here &h) const override { return lane.needs(outside(h)); }
	std::vector<Name> made_of(const Name &job) const override;
	bool sliced(int sg, uint8_t j, int32_t i) const override { return lane.sliced(sg, j, i); }
	bool makes_on_demand(const Name &n) const override;
	Values::Bytes to_give(const Name &n, Class) const override;	// its bytes, shared; a slice it does not hold, cut of the whole
	void gave(const Name &n, Class, uint64_t now) override { lane.run->values.asked(n, now); }	// (it was asked for now: kept while it is)
	// the rows of a step whose tokens it has, of the tables its storage holds
	bool stores(const Name &n) const override { return n.kind == Kind::rows && makes_on_demand(n) && made_of(n).empty(); }
	bool will_have(const Name &n) const override;
	Give::WillHave will_have_by() const override;
	void make();	// what it was asked to make for others and can: begun
	std::vector<Name> take_held_changed() { return lane.take_held_changed(); }	// the names whose being held changed since the last call
	// ... and made, or not: the compute side's answer and the storage's, of the run as it is still (who gives them
	// judges that)
	void head_made(int32_t step, std::vector<char> &&argmax, uint64_t now);
	void rows_read(int g, int32_t step, bool ok, std::vector<char> &&data, uint64_t now);
	std::string waits(uint64_t now) const override;	// its KV cache and step, what it asks and of whom

	// What the lane is given of the node, as things are now: the time, the role, whether the node is to leave its
	// shard; of what others ask of the run, what the run itself goes by
	Outside outside(const Here &h) const;

	// ---- what is kept of its asks
	// What the run wants (Sources::say_wants), its needs laid out anew when the lane's own state or the process's is other
	// than they were laid out by (Key)
	void say_wants(const Sources &src, const std::vector<Peers::Changed> &heard) override;
	uint64_t stopped_at() const override { return lane.run->kv.stopped_at; }
	// The farthest step that is known to be made on this stage: that of the last token made (each stage made every step
	// through it; the prompt's tokens, had from the start, say nothing); or the farthest a node of it, or of a stage after
	// it, has said its KV cache was after. What was made was made, however long ago it was said and whatever became of
	// that node since
	int32_t made_to(int stage) const override;
	std::vector<int32_t> said_made;		// ... that, by stage, of all the nodes said while the run lasts
	void says_made(int32_t shard, int32_t step)	// a node on this shard has made this step (each stage's number goes up once a step)
	{
		for (int g = shard < 0 ? -1 : lane.host.layout.stage(shard); g >= 0 && said_made[(size_t)g] < step; g--)
			said_made[(size_t)g] = step;
	}
	// a piece of one of its request's values it does not hold
	bool takes(const Name &n) const override { return n.request && lane.run && lane.told.request() == n.request && !lane.held(n) && !lane.host.headers.holds(n); }
	void put(const Name &n, std::vector<char> &&bytes) override { lane.put(n, std::move(bytes)); }
	struct Key {
		bool request = false;		// it has the request
		int32_t shard = -1, loaded = -1;
		bool role = false;
		Told told;
		int32_t cache = NONE, step = NONE;	// its KV cache; the step it computes (NONE: none)
		int waiting = -1;			// ... the all-reduce that step waits at (-1: none)
		bool summed = false;			// ... it has the sums of its own stage's all-reduces (Lane::summed)
		uint64_t jobs = 0, placed = 0;	// Give::jobs_changed, Graph::changes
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

	// The head's part being made for others: the step, and the load epoch it was asked in. Of no KV cache (its input is
	// named by the request and the step alone), so letting go of a KV cache leaves it; of the weights loaded then, so
	// another load ends it with no word (the compute side answers nothing asked before a load)
	struct Heading {
		uint32_t epoch = 0;
		int32_t step = NONE;
	} heading;
};

}	// namespace protocol
