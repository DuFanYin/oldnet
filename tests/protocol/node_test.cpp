// Tests of a node (protocol/node.h) alone, fed datagrams by hand: it takes the values of the request in its lane and of
// no other, whatever comes late; a lane's next request finds nothing of the one before, on it or on its compute side.
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "protocol/node.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Net : NodeNetwork {
	std::vector<std::pair<int, Datagram>> sent;
	void send(int to, std::vector<char> &&bytes) override
	{
		Datagram d;
		decode(bytes, d);
		sent.emplace_back(to, d);
	}
	void log(const std::string &) override {}
	// what it asked last of node `of`, by name
	bool asked(int of, const Name &n) const
	{
		for (const auto &[to, d] : sent)
			for (const Ask &a : d.asks)
				if (to == of && a.name == n)
					return true;
		return false;
	}
};

struct Compute : ComputeSide {
	uint32_t epoch = 0;
	std::vector<StepJob> jobs;
	std::vector<uint32_t> forgotten;
	const std::vector<AllreduceBytes> no_allreduce;
	void compute(StepJob &&j) override { jobs.push_back(std::move(j)); }
	void head(const RunId &, int32_t, std::vector<char> &&) override {}
	void allreduce_in(uint32_t, uint32_t, int32_t, uint32_t, AllreduceInput &&) override {}
	void forget(uint32_t run_no) override { forgotten.push_back(run_no); }
	void snapshot(const RunId &, uint32_t) override {}
	void restore(const RunId &, uint32_t, int32_t, std::vector<char> &&) override {}
	void load(int, uint32_t load_epoch) override { epoch = load_epoch; }
	uint64_t shard_bytes(int) const override { return 1; }
	int rows_history(int) const override { return 0; }
	const std::vector<AllreduceBytes> &allreduce_bytes(int) const override { return no_allreduce; }
	AllreduceBytes handoff_bytes(int) const override { return {}; }
};

// the settings with one of them otherwise (a node takes its settings as it is made)
Settings with(int Settings::*setting, int value)
{
	Settings s;
	s.*setting = value;
	return s;
}

// two stages of one shard, five nodes, requesters from 5 on; node 1 on the last stage; node 4 the coordinator
struct OneNode {
	const Layout layout = block_layout(2, 1, 5, 1);
	Settings set;
	Net net;
	Compute compute;
	NodeStorage storage;
	Node node{ layout, set, 1, net, compute, storage };
	uint64_t t = 1000000;
	Datagram said;		// what node 4 says

	OneNode()
	explicit OneNode(const Layout &of = block_layout(2, 1, 5, 1), int id = 1, const Settings &s = {})
		: layout(of), coordinator(of.N - 1), set(s), node{ layout, set, id, net, compute, storage }
	{
		node.start(t, Life{ 1, 1 }, { 1 });
		node.loaded(t, compute.epoch, true);
		said.from = 4;
		said.self.role = true;
		said.self.coordinator = 4;
		said.sections.resize(1);
		said.sections[0].lane = 0;
		said.sections[0].rec.prompt = true;
	}
	void hears()
	{
		said.stamp = Stamp{ Life{ 1, 4 }, t += 1000000 };
		node.message(t, 4, encode(said));
	}
	void piece(const Name &n, const std::vector<char> &bytes)
	{
		said.piece = piece_at(n, bytes, 0);
		hears();
		said.piece.reset();
	}
	uint64_t unused() const { return node.counts().pieces_unused; }
};

// H(0, i) of a step of one token: its token, then what the stage hands on
std::vector<char> handed(int32_t token, char c)
{
	std::vector<char> b(12, c);
	const int32_t T = 1;
	memcpy(b.data(), &T, 4);
	memcpy(b.data() + 4, &token, 4);
	return b;
}

}	// namespace

TEST(node_takes_its_lanes_requests)
{
	OneNode o;
	const RequestId a{ 5, 1 }, b{ 6, 1 };
	const std::vector<char> req_a = encode_request(Request{ a, 4, 8, { 11 } }), req_b = encode_request(Request{ b, 4, 8, { 22 } });
	// request a admitted: it asks for it of the coordinator, which says it has it
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	CHECK(o.node.told(0).live() && o.node.run_no(0) == 1 && o.net.asked(4, request_name(a)));
	// the request of a lane it is not in: nowhere to go
	o.piece(request_name(b), req_b);
	CHECK(o.unused() == 1 && !o.node.record(0).prompt);
	o.piece(request_name(a), req_a);
	CHECK(o.unused() == 1 && o.node.record(0).prompt && o.node.record(0).cache == EMPTY);
	// step 0's input, asked of stage 0's nodes: b's of the same step is not a's
	o.piece(handed_name(b, 0, 0), handed(22, 'b'));
	CHECK(o.unused() == 2 && o.compute.jobs.empty());
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() == 1) {
		const StepJob &j = o.compute.jobs[0];
		CHECK(j.run.no == 1 && j.run.request == a && j.step == 0 && j.tokens == (std::vector<int32_t>{ 11 }) && j.hidden == std::vector<char>(4, 'a'));
	}
	o.node.done(o.t, o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0, StepResult{ true, 33 });
	CHECK(o.node.record(0).cache == 0 && o.node.tokens(0) == (std::map<int32_t, int32_t>{ { 0, 33 } }));

	// the lane's next request: its own run, from the start, the KV cache of the one before gone
	o.said.sections[0].told = Told{};
	o.said.sections[0].told.admission = Admission{ 2, b };
	o.hears();
	CHECK(o.node.run_no(0) == 2 && o.compute.forgotten == (std::vector<uint32_t>{ 1 }) && o.node.tokens(0).empty());
	CHECK(o.node.record(0) == LaneRecord{});
	o.piece(request_name(b), req_b);
	CHECK(o.node.record(0).cache == EMPTY && o.net.asked(0, handed_name(b, 0, 0)));
	// what comes late of a: its H(0, 0), of the name b now asks for but its request; its compute side's answer
	const uint64_t before = o.unused();
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	o.node.done(o.t, o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0, StepResult{ true, 44 });
	CHECK(o.unused() == before + 1 && o.compute.jobs.size() == 1 && o.node.tokens(0).empty() && o.node.record(0).cache == EMPTY);
	// told of a's admission again by one that has not heard since: b stays
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	CHECK(o.node.told(0).request() == b && o.node.run_no(0) == 2);
	// b done: nothing of it is kept, and it is not begun again
	o.said.sections[0].told.admission = Admission{ 2, b };
	o.said.sections[0].told.done = true;
	o.hears();
	o.said.sections[0].told.done = false;
	o.hears();
	CHECK(!o.node.told(0).live() && o.node.run_no(0) == 0 && o.compute.forgotten == (std::vector<uint32_t>{ 1, 2 }) && o.node.held_bytes() == 0);
}
// part not made; no ask waits with it for what it will do: the part is asked of shard 3's nodes each in its turn, and
// the sum looked for too. Node 7 says its step is made, so it holds the sum: the sum is asked of it
	OneNode o(block_layout(2, 2, 9, 1), 2, with(&Settings::asks_kept, 0));
	// the part is asked of the shard's nodes each in its turn: of node 7, which may hold it, and of node 3 again at its
	// turn, no sooner for what it says it will make. The sum is looked for too
	CHECK(part_of[7] >= 1 && part_of[3] >= 1 && part_of[3] <= part_of[7], std::format("the part asked of 3 {} times, of 7 {}", part_of[3], part_of[7]));
		OneNode o(block_layout(2, 2, 9, 1), 2, with(&Settings::asked_once, once));
	OneNode o(block_layout(2, 2, 9, 1), 2, with(&Settings::asked_once, 1));
		OneNode o(block_layout(2, 1, 5, 1), 1, with(&Settings::last_window_once, once));
