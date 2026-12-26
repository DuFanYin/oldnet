// Tests of a node (protocol/node.h) alone, fed datagrams by hand: it takes the values of the request in its lane and of
// no other, whatever comes late; a lane's next request finds nothing of the one before, on it or on its compute side.
// A sum it lacks is asked of a node that holds it before a part of it that is only to be made. With asks not kept, a value
// is asked of the nodes that may hold it, each in its turn. Asked once, an ask left with the node that is to make the
// value is said again only with something new, once a poll period, or once the value is late.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "protocol/node.h"
#include "tests/check.h"

using namespace protocol;

namespace {

struct Net : NodeNetwork {
	std::vector<std::pair<int, Datagram>> sent;
	std::map<int, Stamp> last;	// the stamp of the last datagram sent to each
	uint32_t group = 0;	// the node's
	void send(int to, std::vector<char> &&bytes) override
	{
		Datagram d;
		if (Piece p; decode_bulk(bytes, group, p))
			d.piece = std::move(p);	// (a datagram of a piece alone: no stamp)
		else {
			decode(bytes, group, d);
			last[to] = d.stamp;
		}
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
	std::vector<uint32_t> forgotten, dropped;	// the runs over; those whose KV cache was let go of
	std::vector<int32_t> heads;			// the steps whose head's rows were asked
	void compute(StepJob &&j) override { jobs.push_back(std::move(j)); }
	void head(const RunId &, int32_t step, std::vector<char> &&) override { heads.push_back(step); }
	void allreduce_in(uint32_t, uint32_t, int32_t, uint32_t, AllreduceInput &&) override {}
	void drop_kv_cache(uint32_t run_no) override { dropped.push_back(run_no); }
	void run_over(uint32_t run_no) override { forgotten.push_back(run_no); }
	void snapshot(const RunId &, uint32_t) override {}
	void restore(const RunId &, uint32_t, int32_t, std::vector<char> &&) override {}
	void load(int, uint32_t load_epoch) override { epoch = load_epoch; }
};

// what a node asked of its storage
struct Store : NodeStorage {
	std::vector<Name> written, held, reads;	// the ranges it wrote; what it holds whole since; the ranges it was to read
	std::vector<std::pair<int, int32_t>> rows;	// the rows it was to read: the stage, the step
	std::vector<std::pair<CheckpointId, bool>> checkpoint_reads;	// the checkpoints it was to read, whether to start from
	void checkpoint_read(const CheckpointId &c, bool start) override { checkpoint_reads.emplace_back(c, start); }
	void range_read(const Name &range, uint64_t, size_t) override { reads.push_back(range); }
	void range_write(const Name &range, uint64_t, std::vector<char> &&) override { written.push_back(range); }
	void stored(const Name &whole) override { held.push_back(whole); }
	void rows_read(uint32_t, int g, int32_t step, int, std::vector<int32_t> &&) override { rows.emplace_back(g, step); }
	std::vector<std::pair<LogId, Name>> logged, log_reads;	// the values put to its logs, and read; the logs dropped
	std::vector<LogId> logs_dropped;
	void log_put(const LogId &id, const Name &n, std::shared_ptr<const std::vector<char>>) override { logged.emplace_back(id, n); }
	void log_read(const LogId &id, const Name &n, bool) override { log_reads.emplace_back(id, n); }
	void log_drop(const LogId &id) override { logs_dropped.push_back(id); }
	std::vector<StoredLog> found;	// the logs it held as the process started
	std::vector<StoredLog> logs_held() const override { return found; }
	int restarts = 0;	// the times it was to be emptied, and the process started again
	void restart_emptied() override { restarts++; }
};

// the model's shape the tests' nodes are given: a step waits at no all-reduce but the handoff's and the head's, whose
// partial sums are of no bytes a token; no rows' history; a shard's weights one byte, one range (or so many bytes), and a
// stage's tables one byte
ModelShape shape_of(const Layout &l, uint64_t shard_bytes = 1)
{
	ModelShape m(l.G);
	for (int g = 0; g < l.G; g++) {
		m.stages[(size_t)g].shard_bytes = shard_bytes;
		m.stages[(size_t)g].tables_bytes = l.reads_tables(g) ? 1 : 0;
	}
	return m;
}

// the settings with one of them otherwise (a node takes its settings as it is made)
Settings with(int Settings::*setting, int value)
{
	Settings s;
	s.*setting = value;
	return s;
}

// ... and the node of a test compares what it keeps from one settling to the next with the same made anew
Settings verified(Settings s)
{
	s.verify = 1;
	return s;
}

// two stages of one shard, five nodes, requesters from 5 on; node 1 on the last stage; node 4 the coordinator. Or
// another layout, the node on its home shard, the last node the coordinator
struct OneNode {
	const Layout layout;
	const int coordinator;
	Settings set;
	Net net;
	Compute compute;
	Store storage;
	Node node;
	uint64_t t = 1000000;
	Datagram said;		// what the coordinator says

	// emptied: its storage holds nothing (else its home shard's weights and the tables the layout has it hold, loaded)
	explicit OneNode(const Layout &of = block_layout(2, 1, 5, 1), int id = 1, const Settings &s = {}, const std::vector<StoredCheckpoint> &checkpointed = {},
			 bool emptied = false, const std::vector<StoredLog> &logs = {}, uint64_t shard_bytes = 1)
		: layout(of), coordinator(of.N - 1), set(verified(s)), node{ layout, shape_of(layout, shard_bytes), set, id, net, compute, storage }
	{
		net.group = node.group;
		storage.found = logs;
		if (emptied)
			node.start(t, Life{ 1, 1 }, {}, {}, checkpointed);
		else {
			node.start(t, Life{ 1, 1 }, { id % layout.S }, layout.tables_held(id), checkpointed);
			node.input(t, Computed::loaded(compute.epoch, true));
		}
		said.from = coordinator;
		said.self.role = true;
		said.self.coordinator = coordinator;
		said.sections.resize(1);
		said.sections[0].lane = 0;
		said.sections[0].rec.prompt = true;
	}
	void hears()
	{
		said.stamp = Stamp{ Life{ 1, 4 }, t += 1000000 };
		node.input(t, Arrived{ coordinator, encode(said, node.group) });
	}
	// node x says it is on shard q, echoing what the node sent last; follows: the coordinator it says it follows
	void answers(int x, int32_t q) { answers(x, q, coordinator); }
	void answers(int x, int32_t q, int32_t follows)
	{
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, t += 1000000 };
		d.echo = Stamp{ node.evidence().life, t - 1 };
		d.self.shard = q;
		d.self.coordinator = follows;
		node.input(t, Arrived{ x, encode(d, node.group) });
	}
	// a meeting period on: the node looks who is with it on its shard, and for a shard with no node
	void meets() { node.input(t += node.times.meet, Due{}); }
	// These nodes are gone: for a timeout nobody has known one of them alive, as the coordinator, heard a tick after
	// another, tells the node (the others are); the coordinator itself is on no shard
	void lose(const std::set<int> &nodes)
	{
		said.ago.assign((size_t)layout.N, 0);
		for (int x : nodes)
			said.ago[(size_t)x] = ago_unknown;
		said.entries = { Listing{ coordinator, Life{ 1, 4 }, 1, -1, {}, {} } };
		for (const uint64_t until = t + node.times.timeout + 2 * node.times.meet; t < until;) {
			node.input(t += node.tick_ns(), Due{});
			said.echo = Stamp{ node.evidence().life, t };
			hears();
		}
		said.ago.clear();
		said.entries.clear();
		said.echo = Stamp{};
	}
	void piece(const Name &n, const std::vector<char> &bytes)
	{
		said.piece = piece_at(n, bytes, 0);
		hears();
		said.piece.reset();
	}
	uint64_t unused() const { return node.counts().pieces_unused; }
	// its storage has written what was put to its logs so far
	void writes()
	{
		for (; written < storage.logged.size(); written++)
			node.input(t, Stored::log_written(storage.logged[written].first, storage.logged[written].second));
	}
	size_t written = 0;
	// the one range of its shard's weights comes, and is in its storage: to be loaded
	void weights_come(const Name &range)
	{
		piece(range, std::vector<char>(1, 'w'));
		node.input(t, Stored::range_written(range));
	}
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
	// the step ends with the head's all-reduce, with one shard a stage too: its sum is asked for while the step runs, of
	// the other node of its shard
	CHECK(o.net.asked(3, sum_name(a, 1, head_round, 0)));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, StepResult{ true, 33 }));
	CHECK(o.node.record(0).cache == 0 && o.node.tokens(0) == (std::map<int32_t, int32_t>{ { 0, 33 } }));

	// the lane's next request: its own run, from the start, the KV cache of the one before gone
	o.said.sections[0].told = Told{};
	o.said.sections[0].told.admission = Admission{ 2, b };
	o.hears();
	CHECK(o.node.run_no(0) == 2 && o.compute.forgotten == (std::vector<uint32_t>{ 1 }) && o.node.tokens(0).empty());
	CHECK(o.node.record(0) == LaneRecord{});
	o.piece(request_name(b), req_b);
	// step 0's input, of stage 0's nodes (0, 2 and 4): it is asked of its counterpart among them (node 0: the first on
	// its shard, as this node is on its own), which by the layout is about to make it though it has not answered yet, there
	// being no other that answers and is to: at once. It says nothing in an answer's time: the next of them is asked. The
	// others are not asked for it (node 3, asked for the head's sum of a's step and not heard, is asked again with no name;
	// node 4, asked for a's request and then, b's turn its own, for b's, and not heard since, twice as long after the second)
	CHECK(o.node.record(0).cache == EMPTY);
	CHECK(o.net.asked(4, request_name(b)));
	CHECK(o.net.asked(0, handed_name(b, 0, 0)) && !o.net.asked(2, handed_name(b, 0, 0)) && !o.net.asked(4, handed_name(b, 0, 0)));
	const size_t sent = o.net.sent.size();
	o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	CHECK(o.net.sent.size() == sent + 2 && o.net.asked(2, handed_name(b, 0, 0)) && !o.net.asked(4, handed_name(b, 0, 0)));
	for (size_t k = sent; k < o.net.sent.size(); k++)
		CHECK(o.net.sent[k].second.asking && (o.net.sent[k].first == 2) == !o.net.sent[k].second.asks.empty());
	// what comes late of a: its H(0, 0), of the name b now asks for but its request; its compute side's answer
	const uint64_t before = o.unused();
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, StepResult{ true, 44 }));
	CHECK(o.unused() == before + 1 && o.compute.jobs.size() == 1 && o.node.tokens(0).empty() && o.node.record(0).cache == EMPTY);
	// told of a's admission again by one that has not heard since: b stays
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	CHECK(o.node.told(0).request() == b && o.node.run_no(0) == 2);
	// b done: nothing of it is kept, and it is not begun again (a's values, which it was told no end of, are its log's)
	o.said.sections[0].told.admission = Admission{ 2, b };
	o.said.sections[0].told.done = true;
	o.hears();
	o.said.sections[0].told.done = false;
	o.hears();
	CHECK(o.node.held_bytes() == 12);	// ... not written yet
	o.writes();
	CHECK(!o.node.told(0).live() && o.node.run_no(0) == 0 && o.compute.forgotten == (std::vector<uint32_t>{ 1, 2 }) && o.node.held_bytes() == 0);
}

// A step's values go into its stage's log as they come to be held, each put to the storage once: what it takes (what the
// stage before hands on), what it comes to have (the head's sum), what it makes (what it hands on to the head); not the
// request nor the token. Once each of step 0's is put the log is put through step 0, written or not; the storage's word
// that one is written leaves it in the log, no more being written. The lane given to another request before this one is over: its log stays,
// and the next run of the request has it again. The request over: its log is dropped. Node 1, on the last stage
TEST(node_logs_a_steps_values)
{
	OneNode o;
	const RequestId a{ 5, 1 }, b{ 6, 1 };
	const LogId log{ a, 1 };
	const std::vector<char> req = encode_request(Request{ a, 4, 8, { 11 } });
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), req);
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	const Ticket step0{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.piece(sum_name(a, 1, head_round, 0), std::vector<char>(4, 's'));
	o.node.input(o.t, Computed::hidden(step0, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::done(step0, StepResult{ true, 33 }));
	const std::vector<Name> step0_logged{ handed_name(a, 0, 0), sum_name(a, 1, head_round, 0), handed_name(a, 1, 0) };
	CHECK(o.storage.logged.size() == 3);
	for (size_t i = 0; i < o.storage.logged.size() && i < 3; i++)
		CHECK(o.storage.logged[i].first == log && o.storage.logged[i].second == step0_logged[i], o.storage.logged[i].second.str());
	CHECK(o.node.log(log) && o.node.log(log)->putting().size() == 3 && o.node.log_to(0).shared == 0 && o.node.record(0).log_to == o.node.log_to(0));
	for (const Name &n : step0_logged)
		o.node.input(o.t, Stored::log_written(log, n));
	CHECK(o.node.log(log)->has(step0_logged[2]) && o.node.log(log)->putting().empty() && o.node.log_to(0).shared == 0);
	// the lane's next request before a is over: a's log stays, and comes back with a
	o.said.sections[0].told = Told{};
	o.said.sections[0].told.admission = Admission{ 2, b };
	o.hears();
	CHECK(o.storage.logs_dropped.empty() && o.node.log(log) && o.node.log(log)->has(step0_logged[0]) && o.node.log_to(0).shared == EMPTY);
	o.said.sections[0].told.admission = Admission{ 3, a };
	o.hears();
	o.piece(request_name(a), req);
	CHECK(o.node.run_no(0) == 3 && o.node.log_to(0).shared == 0 && o.storage.logs_dropped.empty() && o.storage.logged.size() == 3);
	// a done: its log is dropped
	o.said.sections[0].told.done = true;
	o.hears();
	CHECK(o.storage.logs_dropped == std::vector<LogId>{ log } && !o.node.log(log));
}

// A lane's run with no KV cache replays the steps its stage's log holds. What step 0 took of others (what stage 0 handed
// on, the head's sum) is read of its storage and asked of no node; the step is computed with it as it was the first
// time, and what it makes, in the log already, is written no more. Step 1 is not in the log: its input is asked of
// stage 0, as ever. Node 1, on the last stage: its lane ran a's step 0, went to b, and has a again
TEST(node_replays_its_log)
{
	OneNode o;
	const RequestId a{ 5, 1 }, b{ 6, 1 };
	const LogId log{ a, 1 };
	const Name in = handed_name(a, 0, 0), head = sum_name(a, 1, head_round, 0), next = handed_name(a, 0, 1);
	const std::vector<char> req = encode_request(Request{ a, 4, 8, { 11 } });
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), req);
	o.piece(in, handed(11, 'a'));
	const Ticket first{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.piece(head, std::vector<char>(4, 's'));
	o.node.input(o.t, Computed::hidden(first, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::done(first, StepResult{ true, 33 }));
	for (const auto &[id, n] : o.storage.logged)
		o.node.input(o.t, Stored::log_written(id, n));
	CHECK(o.storage.logged.size() == 3 && o.storage.log_reads.empty());
	o.said.sections[0].told = Told{};
	o.said.sections[0].told.admission = Admission{ 2, b };
	o.hears();
	o.said.sections[0].told.admission = Admission{ 3, a };
	o.hears();
	const size_t sent = o.net.sent.size();
	const auto asked_since = [&](const Name &n) {
		for (size_t k = sent; k < o.net.sent.size(); k++)
			for (const Ask &q : o.net.sent[k].second.asks)
				if (q.name == n)
					return true;
		return false;
	};
	o.piece(request_name(a), req);
	CHECK(o.node.record(0).cache == EMPTY && o.storage.log_reads == (std::vector<std::pair<LogId, Name>>{ { log, in }, { log, head } }));
	CHECK(!asked_since(in) && !asked_since(head) && asked_since(next) && o.compute.jobs.size() == 1);
	o.node.input(o.t, Stored::log_read(log, in, true, handed(11, 'a')));
	CHECK(o.compute.jobs.size() == 2 && o.node.has(0, in));
	if (o.compute.jobs.size() == 2) {
		const StepJob &j = o.compute.jobs[1];
		CHECK(j.run.no == 3 && j.step == 0 && j.tokens == (std::vector<int32_t>{ 11 }) && j.hidden == std::vector<char>(4, 'a'));
		const Ticket again{ o.compute.epoch, 3, j.kv_cache_version, 0 };
		o.node.input(o.t, Stored::log_read(log, head, true, std::vector<char>(4, 's')));
		o.node.input(o.t, Computed::hidden(again, std::vector<char>(4, 'h')));
		o.node.input(o.t, Computed::done(again, StepResult{ true, 33 }));
	}
	CHECK(o.node.record(0).cache == 0 && o.node.tokens(0) == (std::map<int32_t, int32_t>{ { 0, 33 } }) && !o.node.has(0, head));
	CHECK(o.storage.logged.size() == 3 && o.storage.log_reads.size() == 2 && !asked_since(in) && !asked_since(head));
}

// A node fills its log of its stage's nodes (Lane::fill). Two stages of two shards, two nodes each: node 2, on shard 2
// with the request and its weights not loaded. Node 7, on its stage's other shard, says its log is put through step 9:
// node 2 asks it, and no node of stage 0, for what each of the first five steps takes alike (what stage 0 hands on, the
// sum of its handoff, the head's sum): as many steps as its link down takes links up at once, and no step more. What
// comes is put to its log; while that is not written no step more is asked for, and once it is the next five are,
// through the step node 7 said: node 3 says the same by then, and each step's is asked of one of the two, in turn.
// Both say their logs are put through step 6 since (as nodes whose storage was emptied say less): within a poll period
// the steps past it are asked for no more
TEST(node_fills_its_log_of_its_stage)
{
	OneNode o(block_layout(2, 2, 9, 1), 2, Settings{}, {}, true);
	const RequestId a{ 9, 1 };
	const LogId log{ a, 1 };
	const auto takes = [&](int32_t i) { return std::vector<Name>{ handed_name(a, 0, i), sum_name(a, 0, handoff_round, i), sum_name(a, 1, head_round, i) }; };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 12, 8, { 11 } }));
	CHECK(o.node.shard() == 2 && o.node.record(0).prompt && o.node.record(0).cache == NONE);
	o.weights_come(weights_name(2, 0));
	const auto says = [&](int x, int32_t to = 9) {	// node x, on shard 3: its log is put through step `to`
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		d.self.shard = 3;
		d.self.loaded = true;
		d.self.coordinator = o.coordinator;
		d.sections.resize(1);
		d.sections[0].lane = 0;
		d.sections[0].told.admission = Admission{ 1, a };
		d.sections[0].rec.prompt = true;
		d.sections[0].rec.cache = to;
		d.sections[0].rec.log_to = LogTo{ to, to };
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
	};
	says(7);
	for (int32_t i = 0; i < 5; i++)
		for (const Name &n : takes(i)) {
			CHECK(o.net.asked(7, n), n.str());
			for (int x : { 0, 1, 4, 5 })
				CHECK(!o.net.asked(x, n));
		}
	CHECK(!o.net.asked(7, handed_name(a, 0, 5)) && o.storage.logged.empty());
	for (int32_t i = 0; i < 5; i++)
		for (const Name &n : takes(i))
			o.piece(n, n.kind == Kind::handed ? handed(11 + i, 'a') : std::vector<char>(4, 's'));
	CHECK(o.storage.logged.size() == 15 && o.storage.logged.front().first == log);
	o.node.input(o.t += o.node.tick_ns(), Due{});
	CHECK(!o.net.asked(7, handed_name(a, 0, 5)));	// what was filled waits for the storage
	says(3);
	for (const auto &[id, n] : o.storage.logged)
		o.node.input(o.t, Stored::log_written(id, n));
	o.node.input(o.t += o.node.tick_ns(), Due{});
	std::set<int> of;	// the nodes the next five steps' are asked of
	for (int32_t i = 5; i < 10; i++) {
		const int x = o.net.asked(7, takes(i).front()) ? 7 : 3;
		of.insert(x);
		for (const Name &n : takes(i))
			CHECK(o.net.asked(x, n) && !o.net.asked(10 - x, n), n.str());
	}
	CHECK(of == (std::set<int>{ 3, 7 }));
	CHECK(!o.net.asked(7, handed_name(a, 0, 10)) && !o.net.asked(3, handed_name(a, 0, 10)) && o.node.record(0).cache == NONE);
	says(7, 6);
	says(3, 6);
	const auto asked_of_either = [&](int32_t i) { return o.net.asked(7, handed_name(a, 0, i)) || o.net.asked(3, handed_name(a, 0, i)); };
	for (int k = 0; k < 8; k++)	// (what one said before stands until the period's reading)
		o.node.input(o.t += o.node.tick_ns(), Due{});
	CHECK(asked_of_either(8));
	const auto goes_on = [&](double ms) {	// both answer all the while, and say no more
		for (uint64_t t = o.t; o.t - t < ms_ns(ms);) {
			o.node.input(o.t += o.node.tick_ns(), Due{});
			says(7, 6);
			says(3, 6);
		}
	};
	goes_on(o.set.poll_ms);
	o.net.sent.clear();
	goes_on(4 * o.set.ask_again_ms);
	CHECK(asked_of_either(5) && asked_of_either(6) && !asked_of_either(7) && !asked_of_either(8));
}

// What it fills its log with waits for its storage with what its other logs have waiting: node 2's lane is told the next
// request with five steps of the last one's not written, and asks for none of the next one's log; for one step of it as
// one of those is written, and for five once they all are
TEST(node_fills_no_more_than_its_storage_takes)
{
	OneNode o(block_layout(2, 2, 9, 1), 2, Settings{}, {}, true);
	o.weights_come(weights_name(2, 0));
	const RequestId a{ 9, 1 }, b{ 9, 2 };
	const auto takes = [&](const RequestId &r, int32_t i) { return std::vector<Name>{ handed_name(r, 0, i), sum_name(r, 0, handoff_round, i), sum_name(r, 1, head_round, i) }; };
	const auto begins = [&](uint32_t no, const RequestId &r) {	// the lane is told r, and node 7, on shard 3, says its log of it is put through step 9
		o.said.sections[0].told.admission = Admission{ no, r };
		o.hears();
		o.piece(request_name(r), encode_request(Request{ r, 12, 8, { 11 } }));
		Datagram d;
		d.from = 7;
		d.stamp = Stamp{ Life{ 1, 17 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		d.self.shard = 3;
		d.self.loaded = true;
		d.self.coordinator = o.coordinator;
		d.sections.resize(1);
		d.sections[0].lane = 0;
		d.sections[0].told.admission = Admission{ no, r };
		d.sections[0].rec.prompt = true;
		d.sections[0].rec.cache = 9;
		d.sections[0].rec.log_to = LogTo{ 9, 9 };
		o.node.input(o.t, Arrived{ 7, encode(d, o.node.group) });
	};
	const auto asked = [&](const RequestId &r) {	// how many steps of r's log are asked for
		int k = 0;
		for (int32_t i = 0; i < 10; i++)
			k += o.net.asked(7, handed_name(r, 0, i));
		return k;
	};
	const auto written = [&](int32_t i) {
		for (const Name &n : takes(a, i))
			o.node.input(o.t, Stored::log_written(LogId{ a, 1 }, n));
		o.node.input(o.t += o.node.tick_ns(), Due{});
	};
	begins(1, a);
	CHECK(asked(a) == 5);
	for (int32_t i = 0; i < 5; i++)
		for (const Name &n : takes(a, i))
			o.piece(n, n.kind == Kind::handed ? handed(11 + i, 'a') : std::vector<char>(4, 's'));
	CHECK(o.node.steps_unwritten() == 5);
	begins(2, b);
	CHECK(asked(b) == 0, std::format("{} steps", asked(b)));
	written(0);
	CHECK(asked(b) == 1, std::format("{} steps", asked(b)));
	for (int32_t i = 1; i < 5; i++)
		written(i);
	CHECK(asked(b) == 5 && o.node.steps_unwritten() == 0, std::format("{} steps", asked(b)));
}

// What comes by its link down for no step that waits takes five places in all: its shard's weights first, then its log,
// then what is one more copy. Node 2, alone on its shard (node 6 is gone), whose storage holds nothing; its shard's weights are four ranges, two on their way (two
// nodes at least are asked), and it asks for three steps of its log: the same three while two ranges have come and its
// storage has written neither, though it asks for one of the two left only. Its weights in its storage, it is to pull the other
// shard the layout has it hold: it fills five steps, and asks for no range of that shard until its log is filled
TEST(node_fills_its_log_with_what_its_weights_leave_of_its_link)
{
	Settings set;
	set.range_kb = 1;
	OneNode o(block_layout(2, 2, 9, 2), 2, set, {}, true, {}, 4 * 1024);
	const RequestId a{ 9, 1 };
	const int other = o.layout.stores[2] == std::set<int>{ 2, 3 } ? 3 : -1;
	CHECK(other == 3);
	o.lose({ 6 });
	const auto takes = [&](int32_t i) { return std::vector<Name>{ handed_name(a, 0, i), sum_name(a, 0, handoff_round, i), sum_name(a, 1, head_round, i) }; };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 12, 8, { 11 } }));
	const auto says = [&](int32_t to) {	// node 7, on shard 3 with its weights and shard 2's, says its log is put through step `to`
		Datagram d;
		d.from = 7;
		d.stamp = Stamp{ Life{ 1, 17 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		d.self.shard = 3;
		d.self.loaded = true;
		d.self.coordinator = o.coordinator;
		d.sections.resize(1);
		d.sections[0].lane = 0;
		d.sections[0].told.admission = Admission{ 1, a };
		d.sections[0].rec.prompt = true;
		d.sections[0].rec.cache = to;
		d.sections[0].rec.log_to = LogTo{ to, to };
		o.node.input(o.t, Arrived{ 7, encode(d, o.node.group) });
	};
	const auto asked = [&](const std::function<bool(const Name &)> &of) {	// the names asked now, of anyone
		o.net.sent.clear();
		for (int k = 0; k < 8; k++) {
			o.node.input(o.t += o.node.tick_ns(), Due{});
			says(9);
		}
		std::set<Name> names;
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &x : d.asks)
				if (of(x.name))
					names.insert(x.name);
		return names;
	};
	const auto steps = [&] { return asked([](const Name &n) { return n.kind == Kind::handed; }).size(); };
	const auto ranges = [&](int q) { return asked([&](const Name &n) { return n.kind == Kind::weights && n.at == q; }).size(); };
	says(9);
	CHECK(ranges(2) == 2 && steps() == 3, std::format("{} ranges, {} steps", ranges(2), steps()));
	const auto comes = [&](int32_t r) {	// a range of its shard's weights, in its two pieces
		const std::vector<char> bytes(1024, 'w');
		for (uint32_t off : { 0u, piece_bytes }) {
			o.said.piece = piece_at(weights_name(2, r), bytes, off);
			o.hears();
		}
		o.said.piece.reset();
	};
	comes(0);
	comes(1);
	CHECK(ranges(2) == 1 && steps() == 3, std::format("{} ranges, {} steps", ranges(2), steps()));
	for (int32_t r = 0; r < 4; r++) {
		comes(r);
		o.node.input(o.t, Stored::range_written(weights_name(2, r)));
	}
	o.node.input(o.t, Computed::loaded(o.compute.epoch, true));
	CHECK(o.node.self().loaded && steps() == 5 && ranges(2) == 0 && ranges(other) == 0, std::format("{} steps, {} ranges", steps(), ranges(other)));
	for (int32_t i = 0; i < 10; i++) {
		for (const Name &n : takes(i))
			o.piece(n, n.kind == Kind::handed ? handed(11 + i, 'a') : std::vector<char>(4, 's'));
		o.writes();
		o.node.input(o.t += o.node.tick_ns(), Due{});
	}
	CHECK(steps() == 0 && ranges(other) == 2, std::format("{} steps, {} ranges", steps(), ranges(other)));
}

// A value let go of in memory and held in its log is given of the storage to whoever asks it: node 1 ran a's step 0 and
// its lane runs b now. Asked while the step went on, its lane gave it of its memory, and nothing was read; the step
// done, its memory holds nothing of it; asked then, it is read of the storage once (asked twice meanwhile), and given as
// it comes (the ask kept); and it is held in memory while its pieces wait and as long after as one lost of them may be
// asked for again. Looked for by one that asks only who
// holds it (Ask::ready), it is held all the same: read and given. A value its log holds that
// could not be read: nothing is given, and its storage is to be emptied and its process started again, said once for
// the read. A read that fails once the log is dropped, its request over, is nothing of the storage's
// A node that lacks pieces here and there of a value asks for each run of them, in one datagram: all of them are given
// once the value is read of the log; and what it asked before is not, once it asked again
TEST(node_gives_each_run_asked_of_its_logs)
{
	OneNode o;
	const RequestId a{ 5, 1 };
	const LogId log{ a, 1 };
	const Name in = handed_name(a, 0, 0), head = sum_name(a, 1, head_round, 0), out = handed_name(a, 1, 0);
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(in, handed(11, 'a'));
	const Ticket step0{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.piece(head, std::vector<char>(4, 's'));
	o.node.input(o.t, Computed::hidden(step0, std::vector<char>(5 * piece_bytes, 'h')));
	o.node.input(o.t, Computed::done(step0, StepResult{ true, 33 }));
	for (const auto &[id, n] : o.storage.logged)
		o.node.input(o.t, Stored::log_written(id, n));
	std::vector<char> whole(8 + 5 * piece_bytes, 'h');
	const auto given = [&] {
		std::vector<uint32_t> offs;
		for (const auto &[to, d] : o.net.sent)
			if (to == o.coordinator && d.piece && d.piece->name == out && !d.piece->parity)
				offs.push_back(d.piece->off / piece_bytes);
		std::sort(offs.begin(), offs.end());
		return offs;
	};
	CHECK(!o.node.has(0, out) && given().empty());
	const auto ask = [&](std::vector<uint32_t> pieces) {
		for (uint32_t p : pieces)
			o.said.asks.push_back(Ask{ out, p * (uint32_t)piece_bytes, (uint32_t)piece_bytes });
		o.t += 1000000;
		o.hears();
		o.said.asks.clear();
	};
	ask({ 1 });
	ask({ 0, 2, 4 });
	CHECK(o.storage.log_reads.size() == 1 && given().empty());
	o.node.input(o.t, Stored::log_read(log, out, true, std::move(whole)));
	CHECK(given() == (std::vector<uint32_t>{ 0, 2, 4 }));
}

TEST(node_gives_of_its_logs)
{
	OneNode o;
	const RequestId a{ 5, 1 }, b{ 6, 1 };
	const LogId log{ a, 1 };
	const Name in = handed_name(a, 0, 0), head = sum_name(a, 1, head_round, 0), out = handed_name(a, 1, 0);
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(in, handed(11, 'a'));
	const Ticket step0{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.piece(head, std::vector<char>(4, 's'));
	o.node.input(o.t, Computed::hidden(step0, std::vector<char>(4, 'h')));
	const auto given = [&](const Name &n) {
		return std::count_if(o.net.sent.begin(), o.net.sent.end(),
				     [&](const auto &s) { return s.first == o.coordinator && s.second.piece && s.second.piece->name == n && !s.second.piece->parity; });
	};
	const auto ask = [&](const Name &n) {
		o.said.asks = { Ask{ n, 0, 0 } };
		o.hears();
		o.said.asks.clear();
	};
	ask(out);
	CHECK(o.node.has(0, in) && o.node.has(0, head) && o.node.has(0, out) && given(out) == 1 && o.storage.log_reads.empty());
	o.node.input(o.t, Computed::done(step0, StepResult{ true, 33 }));
	CHECK(!o.node.has(0, in) && !o.node.has(0, head) && !o.node.has(0, out) && o.node.log(log)->has(out) && o.node.record(0).log_to.shared == 0);
	for (const auto &[id, n] : o.storage.logged)
		o.node.input(o.t, Stored::log_written(id, n));
	// its lane runs b: a's log stays
	o.said.sections[0].told = Told{};
	o.said.sections[0].told.admission = Admission{ 2, b };
	o.hears();
	CHECK(!o.node.has(0, in) && o.node.log(log) && o.node.log(log)->has(in));
	ask(in);
	ask(in);
	CHECK(o.storage.log_reads == (std::vector<std::pair<LogId, Name>>{ { log, in } }) && given(in) == 0);
	o.node.input(o.t, Stored::log_read(log, in, true, handed(11, 'a')));
	CHECK(given(in) == 1);
	ask(in);	// (not given: the ask crossed it)
	CHECK(given(in) == 1);
	o.t += ms_ns(2 * o.set.ask_again_ms - 5);
	ask(in);	// asked for a while after, it was lost: it is in memory still, and given with nothing read
	CHECK(given(in) == 2 && o.storage.log_reads.size() == 1 && o.node.held_bytes() > 0);
	const uint64_t held = o.node.held_bytes();
	o.node.input(o.t += ms_ns(2 * o.set.ask_again_ms), Due{});
	CHECK(o.node.held_bytes() == held);
	o.node.input(o.t += ms_ns(2 * o.set.tick_ms), Due{});	// so long after the last of it left it goes
	CHECK(o.node.held_bytes() < held);
	ask(in);	// and is read again
	CHECK(o.storage.log_reads.size() == 2 && given(in) == 2);
	o.node.input(o.t, Stored::log_read(log, in, true, handed(11, 'a')));
	CHECK(given(in) == 3);
	o.storage.log_reads.resize(1);
	// looked for by who holds it
	o.said.asks = { Ask{ head, 0, 0, true } };
	o.hears();
	o.said.asks.clear();
	CHECK(o.storage.log_reads.size() == 2 && o.storage.log_reads.back().second == head && given(head) == 0);
	o.node.input(o.t, Stored::log_read(log, head, true, std::vector<char>(4, 's')));
	CHECK(given(head) == 1);
	// not read, of what the log holds
	o.t += ms_ns(100);
	ask(out);
	CHECK(o.storage.log_reads.size() == 3 && o.storage.log_reads.back().second == out && o.storage.restarts == 0);
	o.node.input(o.t, Stored::log_read(log, out, false, {}));
	CHECK(given(out) == 1);
	CHECK(o.storage.restarts == 1);
	// a's lane again, and a done while a value of its log is read: the read finds no log, and that is no fault
	o.said.sections[0].told = Told{};
	o.said.sections[0].told.admission = Admission{ 3, a };
	o.hears();
	ask(out);
	CHECK(o.storage.log_reads.size() == 4 && o.storage.log_reads.back().second == out);
	o.said.sections[0].told.done = true;
	o.hears();
	CHECK(!o.node.log(log));
	o.node.input(o.t, Stored::log_read(log, out, false, {}));
	CHECK(o.storage.restarts == 1);
}

// An ask is judged by when it came, not by when it is answered: asked again by an ask that crossed what was given, the
// value is not given twice, though it is read of the log and answered long after; asked later than that, it is given,
// for what was given was lost. Node 1, on the last stage: its step goes on, and is done
TEST(node_answers_an_ask_by_when_it_came)
{
	OneNode o;
	const RequestId a{ 5, 1 };
	const LogId log{ a, 1 };
	const Name out = handed_name(a, 1, 0);
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	const Ticket step0{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.node.input(o.t, Computed::hidden(step0, std::vector<char>(4, 'h')));
	const auto given = [&] {
		return std::count_if(o.net.sent.begin(), o.net.sent.end(), [&](const auto &s) { return s.second.piece && s.second.piece->name == out && !s.second.piece->parity; });
	};
	o.said.asks = { Ask{ out, 0, 0 } };
	o.hears();
	CHECK(given() == 1);
	o.node.input(o.t, Computed::done(step0, StepResult{ true, 33 }));
	o.hears();
	CHECK(given() == 1 && o.storage.log_reads == (std::vector<std::pair<LogId, Name>>{ { log, out } }));
	o.said.asks.clear();
	o.node.input(o.t += ms_ns(3 * o.set.ask_again_ms), Stored::log_read(log, out, true, std::vector<char>(4, 'h')));	// (the ask is one still said)
	CHECK(given() == 1);
	o.said.asks = { Ask{ out, 0, 0 } };
	o.hears();
	CHECK(given() == 2 && o.storage.log_reads.size() == 1);
}

// Asked for a value, a node says in the datagram that answers the ask how it is here (Answer): held, with nothing before
// it; held in its log and to be read; not held, the ask kept, where its lane runs the request (a later step's, which it
// is to make); not held, where no lane and no log of its has it. Node 1 ran a's step 0, then its lane runs b
TEST(node_answers_what_it_holds)
{
	OneNode o;
	const RequestId a{ 5, 1 }, b{ 6, 1 };
	const LogId log{ a, 1 };
	const Name in = handed_name(a, 0, 0), head = sum_name(a, 1, head_round, 0), out = handed_name(a, 1, 0);
	const Name later = handed_name(a, 1, 5), other = handed_name(RequestId{ 7, 1 }, 1, 0);
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(in, handed(11, 'a'));
	const Ticket step0{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.piece(head, std::vector<char>(4, 's'));
	o.node.input(o.t, Computed::hidden(step0, std::vector<char>(4, 'h')));
	// what the node answers the coordinator of the values it asks for
	const auto answers = [&](const std::vector<Name> &ns) {
		o.net.sent.clear();
		o.said.asking = true;
		for (const Name &n : ns)
			o.said.asks.push_back(Ask{ n, 0, 0 });
		o.hears();
		o.said.asks.clear();
		o.said.asking = false;
		std::vector<Answer> said;
		for (const auto &[to, d] : o.net.sent)
			if (to == o.coordinator)
				said.insert(said.end(), d.answers.begin(), d.answers.end());
		return said;
	};
	CHECK(answers({ out, later, other }) == (std::vector<Answer>{ Answer{ out, true, 0 }, Answer{ later, false, 0, false, true }, Answer{ other } }));
	CHECK(answers({}).empty());
	// the step done, its lane runs b: a's values are let go of in memory, its log stays
	o.node.input(o.t, Computed::done(step0, StepResult{ true, 33 }));
	for (const auto &[id, n] : o.storage.logged)
		o.node.input(o.t, Stored::log_written(id, n));
	o.said.sections[0].told = Told{};
	o.said.sections[0].told.admission = Admission{ 2, b };
	o.hears();
	CHECK(!o.node.has(0, in) && o.node.log(log) && o.node.log(log)->has(in));
	CHECK(answers({ in }) == (std::vector<Answer>{ Answer{ in, true, 0, true } }) && o.storage.log_reads.size() == 1);
	o.node.input(o.t, Stored::log_read(log, in, true, handed(11, 'a')));
	CHECK(answers({ in, other }) == (std::vector<Answer>{ Answer{ in, true, 0 }, Answer{ other } }));
}

// However many nodes ask at once for what its log holds, a node reads two values at a time, the first asked first, and the
// askers hear that it reads: what it holds in memory for others does not grow with them. Three nodes ask for the same
// three values and one for a fourth; each value is read once, and given to every node that asked for it
TEST(node_reads_a_few_of_its_logs_at_once)
{
	OneNode o(block_layout(2, 1, 9, 1), 1, with(&Settings::checkpoint_every, 0));
	const RequestId a{ 9, 1 }, b{ 10, 1 };
	const LogId log{ a, 1 };
	std::vector<Name> held;
	for (int32_t i = 0; i < 4; i++)
		held.push_back(handed_name(a, 0, i));
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 8, 8, { 11 } }));
	for (int32_t i = 0; i < 4; i++) {
		o.piece(held[(size_t)i], handed(i == 0 ? 11 : 32 + i, 'a'));	// (of the token the step before gave)
		CHECK(o.compute.jobs.size() == (size_t)i + 1);
		const Ticket step{ o.compute.epoch, 1, o.compute.jobs.back().kv_cache_version, i };
		o.piece(sum_name(a, 1, head_round, i), std::vector<char>(4, 's'));
		o.node.input(o.t, Computed::hidden(step, std::vector<char>(4, 'h')));
		o.node.input(o.t, Computed::done(step, StepResult{ true, 33 + i }));
		o.writes();
	}
	o.said.sections[0].told = Told{};
	o.said.sections[0].told.admission = Admission{ 2, b };
	o.hears();
	for (const Name &n : held)
		CHECK(!o.node.has(0, n) && o.node.log(log)->has(n));
	const auto asks = [&](int32_t x, const std::vector<Name> &ns) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 1 }, o.t += 1000 };
		d.self.shard = x % 2;
		for (const Name &n : ns)
			d.asks.push_back(Ask{ n, 0, 0 });
		d.asking = true;
		o.net.sent.clear();
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
		std::vector<Answer> said;
		for (const auto &[to, g] : o.net.sent)
			if (to == x)
				said.insert(said.end(), g.answers.begin(), g.answers.end());
		return said;
	};
	const std::vector<Name> three{ held[2], held[0], held[1] };
	for (int k = 0; k < 3; k++) {
		const std::vector<Answer> said = asks(3 + 2 * k, three);
		CHECK(said.size() == 3);
		for (uint32_t i = 0; i < said.size(); i++)
			CHECK(said[i] == (Answer{ three[i], true, 0, true }));
	}
	CHECK(asks(7, { held[3] }).size() == 1);
	std::vector<Name> reads;
	const auto were_read = [&] {
		reads.clear();
		for (const auto &[id, n] : o.storage.log_reads)
			reads.push_back(n);
		return reads;
	};
	CHECK(were_read() == (std::vector<Name>{ held[2], held[0] }));
	o.net.sent.clear();
	for (size_t k = 0; k < o.storage.log_reads.size() && k < 10; k++)
		o.node.input(o.t, Stored::log_read(log, o.storage.log_reads[k].second, true, handed(11, 'a')));
	CHECK(were_read() == (std::vector<Name>{ held[2], held[0], held[1], held[3] }));
	std::map<Name, std::vector<int>> to;
	for (const auto &[x, d] : o.net.sent)
		if (d.piece && !d.piece->parity)
			to[d.piece->name].push_back(x);
	CHECK(to[held[0]] == (std::vector<int>{ 3, 5, 7 }) && to[held[1]] == to[held[0]] && to[held[2]] == to[held[0]] && to[held[3]] == (std::vector<int>{ 7 }));
}

// A node that says it holds a value and gives nothing of it is not stayed with, whatever it goes on saying: node 1 lacks
// what stage 0 hands on of step 0, held by nodes 0 and 2, by their records. Node 0, asked, says twice that it is leaving
// and gives nothing: node 2 is asked. It says it holds it not: with no other node left to ask, the turn is over, and the
// next begins with node 0 again, no sooner than an ask's time after the last
TEST(node_takes_a_value_of_the_next_when_one_gives_nothing)
{
	OneNode o;
	const RequestId a{ 5, 1 };
	const Name n = handed_name(a, 0, 0);
	o.said.sections[0].told.admission = Admission{ 1, a };
	const auto says = [&](int32_t x, const std::vector<Answer> &answers) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 3 }, o.t += 1000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 500 };
		d.self.shard = x % 2;
		d.self.loaded = true;
		d.self.coordinator = o.coordinator;
		d.sections.resize(1);
		d.sections[0].lane = 0;
		d.sections[0].told.admission = Admission{ 1, a };
		d.sections[0].rec.prompt = true;
		if (x % 2 == 0)
			d.sections[0].rec.cache = 0;
		d.answers = answers;
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
	};
	o.hears();
	for (int32_t x : { 0, 2, 3 })
		says(x, {});
	o.net.sent.clear();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	CHECK(o.net.asked(0, n) && !o.net.asked(2, n));
	const auto next = [&](double ms) {	// the nodes asked for it that long after
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(ms), Due{});
		std::vector<int> out;
		for (int x = 0; x < 5; x++)
			if (o.net.asked(x, n))
				out.push_back(x);
		return out;
	};
	says(0, { Answer{ n, true, 0 } });
	CHECK(next(o.set.ask_again_ms) == (std::vector<int>{ 0 }));
	says(0, { Answer{ n, true, 0 } });
	CHECK(next(o.set.tick_ms).empty());	// (not before the value is to be asked for again)
	CHECK(next(o.set.ask_again_ms) == (std::vector<int>{ 2 }));
	// (nodes 3 and 4, which take it for the same step and do not say they hold it, are the turn's others)
	for (int k = 0; k < 2; k++) {
		o.net.sent.clear();
		says(2, { Answer{ n } });
		if (k == 0)
			CHECK(o.net.asked(3, n) != o.net.asked(4, n));	// at once
		next(o.set.ask_again_ms);
	}
	int until = 0;
	while (until < 10 && next(o.set.ask_again_ms) != (std::vector<int>{ 0 }))
		until++;
	CHECK(until < 4, std::format("asked again after {}", until));
	// what it said before it was gone from is compared with nothing it says now: it is stayed with until it says twice
	// again that nothing comes nearer
	says(0, { Answer{ n, true, 0 } });
	CHECK(next(o.set.ask_again_ms) == (std::vector<int>{ 0 }));
	says(0, { Answer{ n, true, 0 } });
	next(o.set.tick_ms);
	CHECK(next(o.set.ask_again_ms) != (std::vector<int>{ 0 }));
}

// What a step's job says of the step after, for the compute side (StepJob::again, next): whether it is of as many tokens,
// so that what is built for this step serves that one; and a prompt's next chunk, where the node reads the tables, for
// its rows to be read ahead. Node 0, on stage 0: a prompt of four tokens in chunks of two, then three tokens to generate
TEST(node_says_the_step_after)
{
	OneNode o(block_layout(2, 1, 5, 1), 0);
	const RequestId a{ 5, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 3, 2, { 11, 12, 13, 14 } }));
	auto done = [&](int32_t step) {
		const uint32_t version = o.compute.jobs.back().kv_cache_version;
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, step }, std::vector<char>(4, 'h')));
		o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, step }, StepResult{}));
	};
	// the prompt's first chunk: the second is of two tokens too, and they are these
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	CHECK(o.compute.jobs[0].step == 0 && o.compute.jobs[0].T == 2 && o.compute.jobs[0].again && o.compute.jobs[0].next == (std::vector<int32_t>{ 13, 14 }));
	done(0);
	// its last: the step after is a generated token's, of one
	CHECK(o.compute.jobs.size() == 2);
	if (o.compute.jobs.size() != 2)
		return;
	CHECK(o.compute.jobs[1].step == 1 && o.compute.jobs[1].T == 2 && !o.compute.jobs[1].again && o.compute.jobs[1].next.empty());
	// a prompt of one token: the step after is a generated token's, of one too, and no chunk of the prompt; with one
	// token to generate the prompt's step is the request's last, and none is after it
	for (int n_gen : { 2, 1 }) {
		OneNode p(block_layout(2, 1, 5, 1), 0);
		p.said.sections[0].told.admission = Admission{ 1, a };
		p.hears();
		p.piece(request_name(a), encode_request(Request{ a, n_gen, 2, { 11 } }));
		CHECK(p.compute.jobs.size() == 1);
		if (p.compute.jobs.size() == 1)
			CHECK(p.compute.jobs[0].T == 1 && p.compute.jobs[0].again == (n_gen == 2) && p.compute.jobs[0].next.empty());
	}
}

// A step begins once what it takes is there, however far the others are: node 0, on stage 0, computes the chunks of a
// prompt one after another, none of the others' made and the low watermark before the first; its storage keeps up. Of
// the steps done its memory holds nothing
TEST(node_begins_a_step_however_far_the_others_are)
{
	OneNode o(block_layout(2, 1, 5, 1), 0);
	const RequestId a{ 5, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 3, 2, std::vector<int32_t>(12, 11) }));
	for (int32_t i = 0; i < 6; i++) {
		CHECK(o.compute.jobs.size() == (size_t)i + 1 && o.compute.jobs.back().step == i);
		if (o.compute.jobs.size() != (size_t)i + 1)
			return;
		const uint32_t version = o.compute.jobs.back().kv_cache_version;
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, i }, std::vector<char>(4, 'h')));
		CHECK(o.node.has(0, handed_name(a, 0, i)));
		o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, i }, StepResult{}));
		CHECK(!o.node.has(0, handed_name(a, 0, i)) && o.node.record(0).cache == i && o.node.record(0).log_to.shared == i);
		o.writes();
	}
	CHECK(o.compute.jobs.size() == 6);	// step 6 takes the token of step 5
	CHECK(o.node.counts().steps_held_back == 0);
}

// ... and once its storage has written what the steps before it gave, but for the last one's: with a storage that writes
// nothing the node goes no further than two steps, all it takes there, and goes on as the first of them is written,
// whatever the others do. What waits to be written it holds, though no step takes it any more
TEST(node_begins_no_step_while_its_storage_is_behind)
{
	OneNode o(block_layout(2, 1, 5, 1), 0);
	const RequestId a{ 5, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 3, 2, std::vector<int32_t>(12, 11) }));
	const auto computes = [&](int32_t i) {
		CHECK(o.compute.jobs.back().step == i);
		const uint32_t version = o.compute.jobs.back().kv_cache_version;
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, i }, std::vector<char>(4, 'h')));
		o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, i }, StepResult{}));
	};
	const uint64_t before = o.node.held_bytes();
	computes(0);
	CHECK(o.compute.jobs.size() == 2 && !o.node.held_back(0) && o.node.steps_unwritten() == 1);
	computes(1);
	CHECK(o.compute.jobs.size() == 2 && o.node.held_back(0) && o.node.record(0).cache == 1 && o.node.steps_unwritten() == 2);
	CHECK(!o.node.has(0, handed_name(a, 0, 0)) && o.node.held_bytes() >= before + 2 * 12);
	for (int k = 0; k < 3; k++)
		o.hears();
	CHECK(o.compute.jobs.size() == 2 && o.node.counts().steps_held_back == 1);	// a step held back, however often looked at
	o.node.input(o.t, Stored::log_written(o.storage.logged[0].first, o.storage.logged[0].second));
	o.written = 1;
	o.hears();
	CHECK(o.compute.jobs.size() == 3 && !o.node.held_back(0) && o.node.steps_unwritten() == 1);
	computes(2);
	CHECK(o.node.held_back(0) && o.node.counts().steps_held_back == 2);
	o.writes();
	o.hears();
	CHECK(o.compute.jobs.size() == 4 && o.node.steps_unwritten() == 0);
}

// Each lane waits for the storage for its own steps, as if its request were alone; and for those of a request no lane
// has any more, which its storage has yet to write all the same. Two lanes, a storage that writes nothing: a step of each
// waits to be written, and both go on; two of the first lane's, and it alone is held back. Its next request is, before
// its first step, for what the last one left
TEST(node_holds_a_lane_back_for_its_own_steps)
{
	OneNode o(block_layout(2, 1, 5, 1), 0, with(&Settings::requests_at_once, 2));
	const RequestId a{ 5, 1 }, b{ 6, 1 }, c{ 5, 2 };
	const auto begins = [&](uint32_t epoch, uint8_t lane, const RequestId &r) {
		o.said.sections.resize(2);
		o.said.sections[1].lane = 1;
		o.said.sections[1].rec.prompt = true;
		o.said.sections[lane].told.admission = Admission{ epoch, r };
		o.hears();
		o.piece(request_name(r), encode_request(Request{ r, 3, 2, std::vector<int32_t>(12, 11) }));
	};
	const auto computes = [&](uint32_t run, int32_t i) {
		const auto j = std::find_if(o.compute.jobs.rbegin(), o.compute.jobs.rend(), [&](const StepJob &x) { return x.run.no == run; });
		CHECK(j != o.compute.jobs.rend() && j->step == i);
		const uint32_t version = j->kv_cache_version;
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, run, version, i }, std::vector<char>(4, 'h')));
		o.node.input(o.t, Computed::done({ o.compute.epoch, run, version, i }, StepResult{}));
	};
	begins(1, 0, a);
	begins(2, 1, b);
	computes(1, 0);
	computes(2, 0);
	CHECK(o.node.steps_unwritten() == 2 && o.compute.jobs.size() == 4 && !o.node.held_back(0) && !o.node.held_back(1));
	computes(1, 1);
	CHECK(o.compute.jobs.size() == 4 && o.node.held_back(0) && !o.node.held_back(1));
	begins(3, 0, c);
	CHECK(o.compute.jobs.size() == 4 && o.node.held_back(0) && o.node.run_no(0) == 3);
	o.writes();
	o.hears();
	CHECK(o.compute.jobs.size() == 5 && o.compute.jobs.back().run.no == 3 && o.compute.jobs.back().step == 0 && !o.node.held_back(0));
}

// A node goes to a shard with no node on it once a node of its own with a lower id said that it is on it, and not before:
// it asks it, and then goes at once, its KV cache let go of in the midst of a step. Two stages of one shard: node 2 on
// shard 0 with node 0
TEST(node_goes_to_a_shard_with_no_node)
{
	OneNode o(block_layout(2, 1, 5, 1), 2);
	const RequestId a{ 5, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 3, 2, { 11, 12, 13, 14 } }));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, 0 }, StepResult{}));
	CHECK(o.node.record(0).cache == 0 && o.compute.jobs.size() == 2);
	// nodes 1 and 3 gone, shard 1 has none. Node 0 said nothing: the node stays, its KV cache and its step with it, and
	// asks node 0 about itself each meeting period
	o.lose({ 1, 3 });
	CHECK(o.node.shard() == 0 && !o.node.self().spare && o.compute.dropped.empty() && o.node.record(0).cache == 0 && o.node.counts().moves == 0);
	o.net.sent.clear();
	o.meets();
	CHECK(o.node.shard() == 0 && std::any_of(o.net.sent.begin(), o.net.sent.end(), [](const auto &s) { return s.first == 0 && s.second.asking && !s.second.meeting; }));
	// node 0 answers that it is on shard 0: the node goes, in the midst of step 1
	o.answers(0, 0);
	o.meets();
	CHECK(o.node.shard() == 1 && o.node.spared_by() == 0 && o.compute.dropped == (std::vector<uint32_t>{ 1 }) && o.node.record(0).cache == NONE && o.node.counts().moves == 1);
}

// A node that takes the coordinator's role over leaves its shard at once: the KV cache it had is let go of in that very
// input. Two stages of one shard; node 2 on shard 0 with node 0, which goes on answering that it is on it, as node 1 does
// of shard 1; the coordinator (node 4) and node 3, before node 2 in the order, fall silent
TEST(node_takes_the_role_over_at_once)
{
	OneNode o(block_layout(2, 1, 5, 1), 2);
	const RequestId a{ 5, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 3, 2, { 11, 12, 13, 14 } }));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, 0 }, StepResult{}));
	CHECK(o.node.record(0).cache == 0 && o.compute.dropped.empty());
	int ticks = 0;
	for (; ticks < 1000 && !o.node.role(); ticks++) {
		CHECK(o.node.record(0).cache != NONE);	// (kept until the very input it takes the role in)
		o.node.input(o.t += o.node.tick_ns(), Due{});
		if (ticks % 40 == 0 && !o.node.role()) {
			o.answers(0, 0, -1);
			o.answers(1, 1, -1);
		}
	}
	CHECK(o.node.role() && o.node.counts().take_overs == 1 && o.node.record(0).cache == NONE && o.compute.dropped == (std::vector<uint32_t>{ 1 }));
}

// A node that steps down from the coordinator's role is on its home shard, wherever it was as it took the role. Node 2,
// of shard 0, goes to shard 1, takes the role over there on the word of node 1, back on it, and steps down as the coordinator
// (node 4) is heard again
TEST(node_steps_down_onto_its_home_shard)
{
	OneNode o(block_layout(2, 1, 5, 1), 2);
	o.answers(0, 0);
	o.lose({ 1, 3 });
	CHECK(o.node.shard() == 1 && !o.node.self().spare);
	for (int ticks = 0; ticks < 1000 && !o.node.role(); ticks++) {
		o.node.input(o.t += o.node.tick_ns(), Due{});
		if (ticks % 40 == 0 && !o.node.role()) {
			o.answers(0, 0, -1);
			o.answers(1, 1, -1);
		}
	}
	CHECK(o.node.role() && o.node.counts().take_overs == 1 && o.node.shard() == 0);
	o.said.echo = o.net.last.at(o.coordinator);
	o.hears();
	CHECK(!o.node.role() && o.node.shard() == 0 && o.node.counts().moves == 1);
}

// A node's record says how far the step it computes is, at the head too: the others, who wait for what it has made of
// the step, find it by its record alone. Two stages of two shards; node 2 on shard 2, the last stage's partner of stage
// 0's shards 0 and 1
TEST(node_record_at_the_head)
{
	OneNode o(block_layout(2, 2, 9, 1), 2);
	const RequestId a{ 9, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1 && o.node.record(0).step == 0 && o.node.record(0).round == -1 && !o.node.record(0).handed);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	// what its stage hands on, the head's input, made: its record says so, and nothing of the head's all-reduce yet
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	CHECK(o.node.record(0).handed && o.node.record(0).round == -1 && o.node.has(0, handed_name(a, 1, 0)));
	// its best of the head's rows: its part of the head's all-reduce is that and the bests of the shards before it whose
	// partner it is, which it asks for
	o.node.input(o.t, Computed::partial({ o.compute.epoch, 1, version, 0 }, head_round, std::vector<char>(8, 'm'), 8));
	CHECK(o.node.record(0).round == -1 && !o.node.has(0, part_name(a, 2, head_round, 0)));
	o.piece(part_name(a, 0, head_round, 0), std::vector<char>(8, 'x'));
	CHECK(o.node.record(0).round == -1);
	o.piece(part_name(a, 1, head_round, 0), std::vector<char>(8, 'y'));
	CHECK(o.node.record(0).round == head_round && o.node.record(0).handed && o.node.record(0).step == 0 && o.node.has(0, part_name(a, 2, head_round, 0)));
	// the step done: of a step made, the record says its KV cache
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, 0 }, StepResult{ true, 33 }));
	CHECK(o.node.record(0).cache == 0 && o.node.record(0).step == NONE && !o.node.record(0).handed && o.node.record(0).round == -1);
}

// The head's part a node's compute side makes for others is of the shard whose weights made it. Two stages of two
// shards; node 4, of shard 0 with node 0, goes to shard 1, which its storage does not hold: it is on shard 1 at once and has
// shard 0 loaded until it has pulled the other's weights. What its compute side makes meanwhile is shard 0's, by name
TEST(node_heads_part_is_of_the_shard_loaded)
{
	OneNode o(block_layout(2, 2, 9, 1), 4);
	const RequestId a{ 9, 1 };
	o.answers(0, 0);
	o.lose({ 1, 5, 6, 7 });
	CHECK(o.node.shard() == 1 && !o.node.shard_loaded());
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	CHECK(o.node.run_no(0) == 1);
	o.node.input(o.t, Computed::head({ o.compute.epoch, 1, 0, 0 }, std::vector<char>(8, 'm')));
	CHECK(o.node.has(0, part_name(a, 0, head_round, 0)) && !o.node.has(0, part_name(a, 1, head_round, 0)));
}

// The head's part a node makes for others is the run's work, of no KV cache: asked of its compute side once, it is made
// and answered whatever becomes of the node's KV cache meanwhile (a new attempt), and is not asked a second time. It is
// of the weights loaded when it was asked: after another load, which answers nothing asked before it, it is asked anew
TEST(node_heads_part_outlives_its_kv_cache)
{
	OneNode o(block_layout(2, 2, 9, 1), 4);
	const RequestId a{ 9, 1 };
	Told &told = o.said.sections[0].told;
	told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	// asked for its shard's part of the head's of step 0: once it has the head's input, its compute side is asked
	o.said.asks = { Ask{ part_name(a, 0, head_round, 0), 0, 65536 } };
	o.hears();
	o.said.asks.clear();
	o.piece(handed_name(a, 1, 0), handed(11, 'h'));
	CHECK(o.compute.heads == (std::vector<int32_t>{ 0 }));
	// a new attempt: its KV cache goes, the head's rows asked do not, and their answer is taken
	told.attempt = Attempt{ 1, EMPTY };
	o.hears();
	CHECK(o.compute.dropped == (std::vector<uint32_t>{ 1 }) && o.compute.forgotten.empty() && o.compute.heads.size() == 1);
	o.node.input(o.t, Computed::head({ o.compute.epoch, 1, 0, 0 }, std::vector<char>(8, 'm')));
	CHECK(o.node.has(0, part_name(a, 0, head_round, 0)) && o.compute.heads.size() == 1);
	// step 1's asked, then the node goes to shard 1 (it holds no KV cache: the next attempt starts from a checkpoint it
	// has yet to take), whose weights it pulls and loads: what was asked is answered no more, and what the part was to be
	// made of goes with it. Asked for shard 1's part of that step, the node takes it again and asks its compute side
	told.attempt = Attempt{ 2, 0 };
	o.hears();
	o.said.asks = { Ask{ part_name(a, 0, head_round, 1), 0, 65536 } };
	o.hears();
	o.said.asks.clear();
	o.piece(handed_name(a, 1, 1), handed(12, 'h'));
	CHECK(o.compute.heads == (std::vector<int32_t>{ 0, 1 }));
	o.answers(0, 0);
	o.lose({ 1, 5, 6, 7 });
	o.piece(weights_name(1, 0), std::vector<char>(1, 'w'));
	o.node.input(o.t, Stored::range_written(weights_name(1, 0)));
	CHECK(o.compute.epoch == 2);
	o.node.input(o.t, Computed::loaded(o.compute.epoch, true));
	CHECK(o.node.shard() == 1 && o.node.shard_loaded() && o.compute.heads.size() == 2 && !o.node.has(0, handed_name(a, 1, 1)));
	o.said.asks = { Ask{ part_name(a, 1, head_round, 1), 0, 65536 } };
	o.hears();
	o.said.asks.clear();
	o.piece(handed_name(a, 1, 1), handed(12, 'h'));
	CHECK(o.compute.heads == (std::vector<int32_t>{ 0, 1, 1 }));
	o.node.input(o.t, Computed::head({ o.compute.epoch, 1, 0, 1 }, std::vector<char>(8, 'n')));
	CHECK(o.node.has(0, part_name(a, 1, head_round, 1)));
}

// The head's part of a step, asked by a node of the last stage that computes that step again: what the part is made of,
// what the last stage handed on of the step, is held until the part is made, though no step of its own takes it; then
// it goes. Node 4, of shard 0, with no step of its own begun: a request of 16 steps, the part asked of step 5
TEST(node_makes_a_heads_part_of_a_step_long_past)
{
	OneNode o(block_layout(2, 2, 9, 1), 4);
	const RequestId a{ 9, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 16, 8, { 11 } }));
	const Name part = part_name(a, 0, head_round, 5), of = handed_name(a, 1, 5);
	o.said.asks = { Ask{ part, 0, 65536 } };
	o.hears();
	o.said.asks.clear();
	CHECK(o.compute.heads.empty());
	o.piece(of, handed(12, 'h'));
	CHECK(o.unused() == 0 && o.compute.heads == (std::vector<int32_t>{ 5 }), std::format("{} pieces unused, {} heads asked", o.unused(), o.compute.heads.size()));
	CHECK(o.node.has(0, of));
	o.node.input(o.t, Computed::head({ o.compute.epoch, 1, 0, 5 }, std::vector<char>(8, 'm')));
	CHECK(o.node.has(0, part) && !o.node.has(0, of));
}

// A storage emptied: the node pulls its shard's weights again and loads them, then pulls the tables the layout has it
// hold. Until they are there it says it has none, and a step's rows are another node's to give; from then it says it
// has them, and reads its rows of its own storage as it would for a node that asked, though its weights were loaded
// with no tables there
TEST(node_pulls_its_tables_again)
{
	OneNode o(block_layout(2, 1, 5, 1), 0, {}, {}, true);	// node 0, of stage 0, which reads tables
	const auto asked = [&](const Name &n) {
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &a : d.asks)
				if (a.name == n)
					return true;
		return false;
	};
	o.hears();
	CHECK(o.node.shard() == 0 && !o.node.shard_loaded() && asked(weights_name(0, 0)) && !asked(tables_name(0, 0)));
	CHECK(o.node.self().storage.lacks == 1 && o.node.self().storage.no_tables);
	o.piece(weights_name(0, 0), std::vector<char>(1, 'w'));
	CHECK(o.storage.written == (std::vector<Name>{ weights_name(0, 0) }));
	o.node.input(o.t, Stored::range_written(weights_name(0, 0)));
	CHECK(o.storage.held == (std::vector<Name>{ weights_name(0, 0) }) && o.compute.epoch == 1);
	o.node.input(o.t, Computed::loaded(o.compute.epoch, true));
	o.hears();
	CHECK(o.node.shard_loaded() && o.node.self().storage.lacks == 0 && o.node.self().storage.no_tables && asked(tables_name(0, 0)));
	// a request: its first step's rows are asked of another node, and nothing is computed without them
	const RequestId a{ 9, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	CHECK(asked(rows_name(a, 0, 0)) && o.compute.jobs.empty() && o.storage.rows.empty());
	// the tables come: its storage holds them, it says so, and reads the step's rows of it
	o.piece(tables_name(0, 0), std::vector<char>(1, 't'));
	o.node.input(o.t, Stored::range_written(tables_name(0, 0)));
	CHECK(o.storage.held == (std::vector<Name>{ weights_name(0, 0), tables_name(0, 0) }) && !o.node.self().storage.no_tables);
	CHECK(o.storage.rows == (std::vector<std::pair<int, int32_t>>{ { 0, 0 } }) && o.compute.jobs.empty());
	o.node.input(o.t, Stored::rows_read(1, 0, 0, true, std::vector<char>(6, 'r')));
	CHECK(o.compute.jobs.size() == 1 && o.compute.jobs[0].rows == std::vector<char>(6, 'r') && o.compute.epoch == 1);
	// ... which its log has no need of: put through the step without them
	const Ticket step0{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.node.input(o.t, Computed::hidden(step0, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::done(step0, StepResult{}));
	CHECK(o.node.record(0).cache == 0 && o.node.record(0).log_to.shared == 0 && !o.node.log(LogId{ a, 0 })->has(rows_name(a, 0, 0)));
}

// The last tables of a stage in the storage of the node that holds the coordinator's role. Two stages of a shard, each
// reading tables, five nodes; node 4's storage is to hold both stages' tables, the others' their own stage's. Emptied,
// it pulls its shard's weights and the other shard's, begins on stage 0's tables, takes the role over, and has those
// tables of node 0, which is gone after; node 2's storage, emptied before, holds its weights again and no tables. So
// stage 0's tables are in node 4's storage alone and stage 1's in those of nodes 1 and 3: every shard can be served
// with a node over, and the coordinator, which says and counts each stage's tables by themselves, admits a request
// that waits. What its storage is still to hold, stage 1's tables, it pulls as any node does, the role or not
TEST(coordinator_holds_the_last_tables_of_a_stage)
{
	Layout layout = block_layout(2, 1, 5, 1);
	layout.stores[4].insert(1);	// (a block's storages are alike: node 4's alone is to hold the other stage's shard besides)
	layout.storers[1].push_back(4);
	layout.table_stages = { 0, 1 };
	OneNode o(layout, 4, {}, {}, true);
	const Evidence &ev = o.node.evidence();
	std::set<int> gone;
	auto says = [&](int from, const Told &told, std::optional<Piece> piece = std::nullopt) {
		Datagram d;
		d.from = from;
		d.stamp = Stamp{ Life{ 1, (uint32_t)from + 1 }, o.t };
		if (auto it = o.net.last.find(from); it != o.net.last.end())
			d.echo = it->second;
		if (from < o.layout.N) {
			d.self.shard = from % o.layout.S;
			d.self.loaded = true;
			if (from == 2)
				d.self.storage = o.layout.off_layout(2, { 0 }, {});
		}
		d.roster = o.node.roster().digest();	// (its roster the same as the node: nothing goes back for it)
		d.sections.push_back(Section{ from < o.layout.N ? (uint8_t)0 : no_lane, told, {} });
		d.piece = std::move(piece);
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
	};
	// a tick, then the answer of every node there: whether the tick was a poll period's
	uint64_t period_at = o.t;
	auto tick = [&] {
		o.node.input(o.t += o.node.tick_ns(), Due{});
		const bool period = o.t - period_at >= o.node.times.poll;
		if (period)
			period_at = o.t;
		for (int x = 0; x < 4; x++)
			if (!gone.count(x) && o.net.last.count(x))
				says(x, Told{});
		return period;
	};
	const auto asked = [&](const Name &n) {
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &a : d.asks)
				if (a.name == n)
					return true;
		return false;
	};
	// its shard's weights, of node 0; loaded, the other shard's, of node 1; then it begins on stage 0's tables
	tick();
	CHECK(asked(weights_name(0, 0)) && !asked(tables_name(0, 0)));
	says(0, Told{}, piece_at(weights_name(0, 0), std::vector<char>(1, 'w'), 0));
	o.node.input(o.t, Stored::range_written(weights_name(0, 0)));
	o.node.input(o.t, Computed::loaded(o.compute.epoch, true));
	tick();
	CHECK(o.node.shard_loaded() && asked(weights_name(1, 0)) && !asked(tables_name(0, 0)) && !o.node.role());
	says(1, Told{}, piece_at(weights_name(1, 0), std::vector<char>(1, 'v'), 0));
	o.node.input(o.t, Stored::range_written(weights_name(1, 0)));
	tick();
	CHECK(asked(tables_name(0, 0)) && !asked(tables_name(1, 0)) && !o.node.role());
	// no coordinator heard for a timeout: it takes the role over (nodes 0 and 2 are on its shard), the tables still to come
	for (int k = 0; k < 1000 && !(o.node.role() && ev.settled_on(0, 4, o.t)); k++)
		tick();
	CHECK(o.node.role() && ev.settled_on(0, 4, o.t));
	says(0, Told{}, piece_at(tables_name(0, 0), std::vector<char>(1, 't'), 0));
	o.node.input(o.t, Stored::range_written(tables_name(0, 0)));
	CHECK(o.storage.held == (std::vector<Name>{ weights_name(0, 0), weights_name(1, 0), tables_name(0, 0) }));
	// node 0 is gone: taken as absent, and every other node heard
	gone.insert(0);
	for (int k = 0; k < 1000 && !(ev.absent(0, o.t) && ev.settled_on(0, 4, o.t)); k++)
		tick();
	CHECK(ev.absent(0, o.t) && ev.settled_on(0, 4, o.t) && o.node.role());
	// a request waits, whole, its requester heard: admitted with what else the coordinator decides, within a poll period
	const RequestId a{ 5, 1 };
	Told waits;
	waits.admission.request = a;
	says(5, waits);
	// (its next comes a link's latency after: the answer it echoes may be stamped a little past this clock, when the
	// node said something else at this very time)
	o.t += 1000;
	says(5, waits, piece_at(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }), 0));
	CHECK(ev.settled_on(0, 4, o.t) && ev.fresh(5, o.t) && o.node.counts().admissions == 0);
	for (int k = 0, periods = 0; k < 1000 && periods < 3 && o.node.counts().admissions == 0; k++)
		periods += tick();
	CHECK(ev.fresh(5, o.t));	// (three poll periods at most: its requester is heard still)
	CHECK(o.node.counts().admissions == 1 && o.node.told(0).live() && o.node.told(0).request() == a);
	// what it says of its storage: both shards' weights and stage 0's tables there, stage 1's not
	const OffLayout &said = o.node.self().storage;
	CHECK(o.layout.stored(4, said) == (std::set<int>{ 0, 1 }) && o.layout.holds_tables(4, said, 0) && !o.layout.holds_tables(4, said, 1));
	// stage 1's tables it asked for once stage 0's were in its storage, holding the role; they come, and it lacks none
	CHECK(asked(tables_name(1, 0)));
	says(1, Told{}, piece_at(tables_name(1, 0), std::vector<char>(1, 'u'), 0));
	o.node.input(o.t, Stored::range_written(tables_name(1, 0)));
	tick();
	CHECK(o.storage.held == (std::vector<Name>{ weights_name(0, 0), weights_name(1, 0), tables_name(0, 0), tables_name(1, 0) }));
	CHECK(o.layout.stored(4, o.node.self().storage) == (std::set<int>{ 0, 1 }) && o.layout.holds_tables(4, o.node.self().storage, 0) &&
	      o.layout.holds_tables(4, o.node.self().storage, 1) && o.node.role());
}

namespace {

// Three stages of a shard each, each reading tables, seven nodes, a block of all three: node 2's storage holds its
// shard's weights, of three ranges, and every stage's tables (and pulls the other shards'). Nodes 0 and 5 ask it, on shards 0 and 2 as
// they say: what node 0 asks of shard 2's weights or of any tables is only one more copy, what node 5 asks of shard 2's
// weights its steps need
struct AskedNode {
	static Layout reading_tables()
	{
		Layout l = block_layout(3, 1, 7, 3);
		l.table_stages = { 0, 1, 2 };
		return l;
	}
	OneNode o{ reading_tables(), 2, {}, {}, false, {}, 3 * Terms{}.range_bytes };

	// range r of shard 2's weights, and an ask for it: of a node on that shard, or as one more copy
	static Name range(int32_t r) { return weights_name(2, r); }
	static Ask asks(const Name &n, Class of = Class::spare) { return Ask{ n, 0, 1, false, of }; }
	// node 2's storage has read it, as long as a range is
	void read(const Name &n) { o.node.input(o.t, Stored::range_read(n, true, std::vector<char>(Terms{}.range_bytes, 'r'))); }

	// what node x says, of its home shard and loaded, and its asks: echoing what it was sent last
	void says(int x, std::vector<Ask> asks = {})
	{
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 1 }, o.t };
		if (auto it = o.net.last.find(x); it != o.net.last.end())
			d.echo = it->second;
		d.self.shard = x % o.layout.S;
		d.self.loaded = true;
		d.sections.push_back(Section{ 0, Told{}, {} });
		d.asks = std::move(asks);
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
	}
	// every other node says, and answers each tick what it was sent (a link's latency later), until nodes 0 and 5 are
	// believed
	bool believes_both()
	{
		for (int x = 0; x < o.layout.N; x++)
			if (x != 2)
				says(x);
		for (int k = 0; k < 1000; k++) {
			o.node.input(o.t += o.node.tick_ns(), Due{});
			o.t += 1000;
			for (int x = 0; x < o.layout.N; x++)
				if (x != 2 && o.net.last.count(x))
					says(x);
			if (o.node.evidence().fresh(0, o.t) && o.node.evidence().fresh(5, o.t))
				return true;
		}
		return false;
	}
};

}	// namespace

// What its storage holds it gives to who is on that shard before one who asks for one more copy: nodes 0 and 5 both ask
// for shard 2's weights, read for both at once, and those for node 5 leave first
TEST(node_gives_a_shard_to_those_on_it_first)
{
	AskedNode a;
	CHECK(a.believes_both());
	const Name w = weights_name(2, 0);
	a.says(0, { a.asks(w) });
	a.says(5, { a.asks(w, Class::bulk) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ w }));
	const size_t before = a.o.net.sent.size();
	a.o.node.input(a.o.t, Stored::range_read(w, true, std::vector<char>(1, 'w')));
	for (int k = 0; k < 10; k++)
		a.o.node.input(a.o.t += a.o.node.tick_ns(), Due{});
	std::vector<int> to;	// whom its pieces went to, in turn
	for (size_t i = before; i < a.o.net.sent.size(); i++)
		if (a.o.net.sent[i].second.piece && a.o.net.sent[i].second.piece->name == w)
			to.push_back(a.o.net.sent[i].first);
	CHECK(std::count(to.begin(), to.end(), 0) > 0 && std::count(to.begin(), to.end(), 5) > 0);
	CHECK(to.front() == 5);
}

// ... and reads as many ranges at once for them as if it read none for one more copy, which has a place of its own: node 0
// asks for two stages' tables, one of them read, the other waiting for that place; then node 5 for all of shard 2's
// weights, two ranges read at once. The third is read once one of them is given and what may be lost of it asked for again,
// whichever node asks on for one more copy of it
TEST(node_reads_a_shard_for_those_on_it_first)
{
	AskedNode a;
	CHECK(a.believes_both());
	const Name t = tables_name(0, 0), u = tables_name(1, 0);
	a.says(0, { a.asks(t), a.asks(u) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ t }));
	const auto five = [&] { a.says(5, { a.asks(a.range(0), Class::bulk), a.asks(a.range(1), Class::bulk), a.asks(a.range(2), Class::bulk) }); };
	five();
	CHECK(a.o.storage.reads == (std::vector<Name>{ t, a.range(0), a.range(1) }), std::format("{} reads", a.o.storage.reads.size()));
	a.says(0, { a.asks(a.range(0)) });
	CHECK(a.o.storage.reads.size() == 3);
	a.read(a.range(0));
	a.o.node.input(a.o.t += ms_ns(2 * a.o.set.ask_again_ms), Due{});
	CHECK(a.o.storage.reads.size() == 3);
	five();
	a.o.node.input(a.o.t += ms_ns(2 * a.o.set.ask_again_ms), Due{});
	a.o.node.input(a.o.t += ms_ns(2 * a.o.set.tick_ms), Due{});
	CHECK(a.o.storage.reads == (std::vector<Name>{ t, a.range(0), a.range(1), a.range(2) }), std::format("{} reads", a.o.storage.reads.size()));
}

// ... and what waited to be read as one more copy is read at once when one on that shard asks for it too: node 0 asks
// for a stage's tables (read, the one more copy read at a time), then for shard 2's weights as well (waiting behind it);
// node 5 asks for them
TEST(node_reads_at_once_what_those_on_its_shard_ask_for_as_well)
{
	AskedNode a;
	CHECK(a.believes_both());
	const Name w = weights_name(2, 0), t = tables_name(0, 0);
	a.says(0, { a.asks(t) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ t }));
	a.says(0, { a.asks(t), a.asks(w) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ t }));
	a.says(5, { a.asks(w, Class::bulk) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ t, w }));
}

// A node whose storage holds a shard's weights, not on that shard, copies the shard's checkpoint the coordinator names as
// the one being completed (and the completed one): not one the low watermark is merely past, nor a later one, so that
// every such node copies the same one until it is completed. Two stages of two shards, a storage holding two shards
TEST(node_copies_the_checkpoint_being_completed)
{
	const Layout two = block_layout(2, 2, 9, 2);
	OneNode o(two, 0);
	int32_t q = -1;
	for (int s : two.stores[0])
		if (s != 0)
			q = s;
	CHECK(q > 0);
	const RequestId a{ 9, 1 };
	Told &told = o.said.sections[0].told;
	told.admission = Admission{ 1, a };
	told.watermark = 7;
	o.said.sections[0].rec.stored = { { q, 0 }, { q, 16 } };	// what the coordinator's node's storage holds
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 40, 8, { 11 } }));
	const auto asks = [&](int32_t c) {
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &k : d.asks)
				if (k.name.kind == Kind::snapshot && k.name.at == q && k.name.step == c)
					return true;
		return false;
	};
	o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	CHECK(!asks(0) && !asks(16));
	told.completing = 0;
	o.hears();
	o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	CHECK(asks(0) && !asks(16));
}

// A datagram that names what is none of the layout's values is none of the group's: not heard, whatever else it says
TEST(node_hears_no_name_out_of_the_layout)
{
	OneNode o(block_layout(2, 2, 9, 1), 0);
	const RequestId a{ 9, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	const uint64_t before = o.node.counts().datagrams_in;
	for (const Name &n : { slice_name(sum_name(a, 0, 0, 0), 2), rows_name(a, 0, -7), part_name(a, 4, head_round, 0) }) {
		o.said.asks = { Ask{ n, 0, 0 } };
		o.hears();
		CHECK(o.node.counts().datagrams_in == before && !o.node.told(0).live());
	}
	o.said.asks.clear();
	o.said.piece = piece_at(slice_name(sum_name(a, 0, 0, 0), 2), std::vector<char>(8, 'x'), 0);
	o.hears();
	CHECK(o.node.counts().datagrams_in == before && !o.node.told(0).live());
	o.said.piece.reset();
	o.hears();
	CHECK(o.node.counts().datagrams_in == before + 1 && o.node.told(0).live());
}

// The checkpoints its storage holds are read for others one at a time, the first asked first, the next once the one read
// is given and what may be lost of it asked for again. Asked for the one it starts from itself, one read serves both. Node 5's holds those of five shards
// after step 24, the attempt's start, and node 21 asks for four of them
TEST(node_reads_a_checkpoint_at_a_time)
{
	const Layout layout = block_layout(3, 3, 22, 5);
	const RequestId a{ 22, 1 };
	const Admission admission{ 1, a };
	const auto of = [&](int32_t q) { return CheckpointId{ 0, admission, q, 24 }; };
	std::vector<StoredCheckpoint> checkpointed;
	std::vector<int32_t> others;
	for (int32_t q : layout.stores[5]) {
		checkpointed.push_back(StoredCheckpoint{ of(q), 0 });
		if (q != 5)
			others.push_back(q);
	}
	OneNode o(layout, 5, {}, checkpointed);
	Told &told = o.said.sections[0].told;
	told.admission = admission;
	told.collected = 30;
	told.completed = 24;
	told.attempt = Attempt{ 1, 24 };
	told.watermark = 24;
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 60, 8, { 11 } }));
	const std::vector<std::pair<CheckpointId, bool>> in_turn{ { of(5), true }, { of(5), false }, { of(others[0]), false }, { of(others[1]), false }, { of(others[2]), false } };
	const auto begun = [&](size_t n) { return o.storage.checkpoint_reads == std::vector(in_turn.begin(), in_turn.begin() + (long)n); };
	CHECK(begun(1) && o.node.record(0).cache == NONE);
	for (int32_t q : { 5, others[0], others[1], others[2] })
		o.said.asks.push_back(Ask{ snapshot_name(a, q, 24), 0, 0 });
	o.hears();
	o.said.asks.clear();
	CHECK(begun(2));
	const auto given = [&](int32_t q) {
		return std::count_if(o.net.sent.begin(), o.net.sent.end(), [&](const auto &s) { return s.second.piece && s.second.piece->name == snapshot_name(a, q, 24) && !s.second.piece->parity; });
	};
	// its own start's, read once for both: it starts from it, and it is given
	o.node.input(o.t, Stored::checkpoint_read(of(5), true, std::vector<char>(4, 'k')));
	CHECK(o.node.record(0).cache == 24 && given(5) == 1 && given(others[0]) == 0 && begun(2));
	// given, it is held a while after it left; then the next is read, asked for still
	const auto next = [&](size_t n) {
		for (int32_t q : { others[0], others[1], others[2] })
			o.said.asks.push_back(Ask{ snapshot_name(a, q, 24), 0, 0 });
		o.hears();
		o.said.asks.clear();
		o.node.input(o.t += ms_ns(2 * o.set.ask_again_ms - 5), Due{});
		CHECK(begun(n));
		o.node.input(o.t += ms_ns(2 * o.set.tick_ms), Due{});
		CHECK(begun(n + 1));
	};
	next(2);
	o.node.input(o.t, Stored::checkpoint_read(of(others[0]), true, std::vector<char>(4, 'k')));
	CHECK(given(others[0]) == 1);
	next(3);
	// one that could not be read is no checkpoint, and the next is read
	o.node.input(o.t, Stored::checkpoint_read(of(others[1]), false, {}));
	CHECK(given(others[1]) == 0 && begun(5) && o.node.record(0).stored.size() == checkpointed.size() - 1);
}

// A node's record tells of a checkpoint step with every shard its storage holds of it, or not of the step: the
// coordinator completes a checkpoint once every shard's is told of (View::advance), and a shard left out of a step is
// one not stored. Three stages of three shards, a storage holding five shards at most (a node of shards 0 - 3 stores
// those four, one of shards 4 - 8 those five); node 5's holds the request's checkpoints of its five shards after seven steps. Told the
// completed one (24) and the attempt's start (8), it keeps those and the later ones, and its record tells of as many
// steps as it may: those two first, then the latest
TEST(node_record_tells_a_checkpoint_step_whole)
{
	const Layout layout = block_layout(3, 3, 22, 5);
	const RequestId a{ 22, 1 };
	const Admission admission{ 1, a };
	const std::vector<int32_t> shards(layout.stores[5].begin(), layout.stores[5].end());
	std::vector<StoredCheckpoint> checkpointed;
	for (int32_t step : { 8, 24, 40, 56, 72, 88, 104 })
		for (int32_t q : shards)
			checkpointed.push_back(StoredCheckpoint{ CheckpointId{ 0, admission, q, step }, 0 });
	Settings set;	// a checkpoint every 16; a record tells of six steps at most
	set.checkpoint_every = 16;
	OneNode o(layout, 5, set, checkpointed);
	Told &told = o.said.sections[0].told;
	told.admission = admission;
	told.collected = 110;
	told.completed = 24;
	told.attempt = Attempt{ 1, 8 };
	told.watermark = 7;
	o.hears();
	CHECK(shards.size() == 5 && stored_steps_most(layout, RequestTerms{ set.checkpoint_every }) == 6);
	std::vector<std::pair<int32_t, int32_t>> whole;
	for (int32_t step : { 24, 8, 104, 88, 72, 56 })
		for (int32_t q : shards)
			whole.emplace_back(q, step);
	CHECK(o.node.record(0).stored == whole);
	// ... and what it sends says the same
	CHECK(!o.net.sent.empty() && !o.net.sent.back().second.sections.empty() && o.net.sent.back().second.sections[0].rec.stored == whole);
	// A node moved from shard to shard holds each step's of other shards, so its record names more shards: it tells of
	// as many steps as their bytes leave room for beside a piece (stored_room). Six shards a step, none twice: three steps
	const Layout wide = block_layout(20, 16, 641, 5);
	const Admission b{ 1, RequestId{ 641, 1 } };
	std::vector<StoredCheckpoint> moved;
	for (int32_t step : { 8, 24, 72, 88, 104 })
		for (int32_t j = 0; j < 6; j++)
			moved.push_back(StoredCheckpoint{ CheckpointId{ 0, b, step + j, step }, 0 });
	OneNode p(wide, 5, set, moved);
	p.said.sections[0].told = told;
	p.said.sections[0].told.admission = b;
	p.hears();
	std::vector<std::pair<int32_t, int32_t>> three;
	for (int32_t step : { 24, 8, 104 })
		for (int32_t j = 0; j < 6; j++)
			three.emplace_back(step + j, step);
	CHECK(stored_bytes_of(18, 3) <= stored_room && stored_bytes_of(24, 4) > stored_room);
	CHECK(p.node.record(0).stored == three);
}

// A sum of a node that holds it, and a part that is to be made soon. Two stages of two shards again: node 2 at the head's
// all-reduce lacks the part of shard 3, of nodes 3 (its counterpart) and 7. Node 3 answers, at the step, its part not
// made: the part is asked of it, and the sum of no one. Node 7 says its step is made, so it holds the sum: the part is
// waited for still, of the node that is to make it soon, and the sum is asked of node 7 only once it has held it for a
// poll period (a stage's nodes are past a step a moment apart, and the first is not asked by all the others at once)
TEST(node_takes_a_sum_held_a_poll_period_after_a_part_to_be_made_soon)
{
	OneNode o(block_layout(2, 2, 9, 1), 2);
	const RequestId a{ 9, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::partial({ o.compute.epoch, 1, version, 0 }, head_round, std::vector<char>(8, 'm'), 8));
	o.piece(part_name(a, 0, head_round, 0), std::vector<char>(8, 'x'));
	o.piece(part_name(a, 1, head_round, 0), std::vector<char>(8, 'y'));
	CHECK(o.node.record(0).round == head_round);
	const Name part = part_name(a, 3, head_round, 0), sum = sum_name(a, 1, head_round, 0);
	// what a node on shard 3 says of the request, with an echo of this node's clock: it answers
	auto says = [&](int from, const LaneRecord &rec) {
		Datagram d;
		d.from = from;
		d.stamp = Stamp{ Life{ 1, (uint32_t)from }, o.t += 1000000 };
		d.echo = Stamp{ Life{ 1, 1 }, o.t };
		d.self.shard = 3;
		d.self.loaded = true;
		d.self.coordinator = o.coordinator;
		d.sections.resize(1);
		d.sections[0].lane = 0;
		d.sections[0].told.admission = Admission{ 1, a };
		d.sections[0].rec = rec;
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
	};
	// what it asks next, and of whom
	auto asks = [&] {
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	};
	LaneRecord at_the_step, past_it;
	at_the_step.prompt = past_it.prompt = true;
	at_the_step.cache = EMPTY;
	at_the_step.step = 0;
	at_the_step.handed = true;
	past_it.cache = 0;
	says(3, at_the_step);
	asks();
	CHECK(o.net.asked(3, part) && !o.net.asked(3, sum) && !o.net.asked(7, sum) && !o.net.asked(7, part));
	says(7, past_it);
	asks();
	CHECK(!o.net.asked(7, sum) && !o.net.asked(7, part) && !o.net.asked(3, sum));
	// (node 7, asked meanwhile for the sum of the all-reduce before and not answering, has fallen quiet by then: the
	// period is not begun again as it is heard)
	o.t += ms_ns(o.set.poll_ms);
	says(3, at_the_step);
	says(7, past_it);
	asks();
	CHECK(o.net.asked(7, sum) && !o.net.asked(3, sum));
}

// An ask kept for what the node then makes no more is answered: the asker left it on a forecast, and is told at once that
// the forecast is over. The layout and the step of the test before; node 2's own part of the head's all-reduce is still
// to be made (it waits for the parts of shards 0 and 1) when node 7, of shard 3, asks for it: the ask is kept. The
// all-reduce's sum comes of another node and the step is done by it, so the part is made no more: node 7 hears what
// node 2 says of itself, its step made, by which it holds the sum
TEST(node_says_an_ask_kept_is_over)
{
	OneNode o(block_layout(2, 2, 9, 1), 2);
	const RequestId a{ 9, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::partial({ o.compute.epoch, 1, version, 0 }, head_round, std::vector<char>(8, 'm'), 8));
	const Name part = part_name(a, 2, head_round, 0), sum = sum_name(a, 1, head_round, 0);
	CHECK(!o.node.has(0, part));
	Datagram d;
	d.from = 7;
	d.stamp = Stamp{ Life{ 1, 7 }, o.t += 1000000 };
	d.echo = Stamp{ Life{ 1, 1 }, o.t };
	d.self.shard = 3;
	d.self.loaded = true;
	d.self.coordinator = o.coordinator;
	d.sections.resize(1);
	d.sections[0].lane = 0;
	d.sections[0].told.admission = Admission{ 1, a };
	d.sections[0].rec.prompt = true;
	d.sections[0].rec.cache = EMPTY;
	d.sections[0].rec.step = 0;
	d.sections[0].rec.handed = true;
	d.asks = { Ask{ part, 0, 0 } };
	d.asking = true;
	o.node.input(o.t, Arrived{ 7, encode(d, o.node.group) });
	// what it says to node 7 with no piece and no ask: how many times, and its KV cache as said last
	auto said_to_7 = [&] {
		std::pair<int, int32_t> s{ 0, NONE };
		for (const auto &[to, g] : o.net.sent)
			if (to == 7 && !g.piece && g.asks.empty() && !g.sections.empty())
				s = { s.first + 1, g.sections[0].rec.cache };
		return s;
	};
	o.net.sent.clear();
	o.piece(sum, std::vector<char>(8, 's'));
	CHECK(said_to_7().first == 0 && !o.node.has(0, part));	// the ask waits: the step is not done
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, 0 }, StepResult{ true, 33 }));
	CHECK(said_to_7() == (std::pair<int, int32_t>{ 1, 0 }), std::format("said to node 7 {} times, its KV cache {}", said_to_7().first, said_to_7().second));
	bool gave = false;
	for (const auto &[to, g] : o.net.sent)
		gave = gave || (to == 7 && g.piece && g.piece->name == part);
	CHECK(!gave);
}

// Asks not kept (Settings::asks_kept 0): a node asks only nodes that may hold the value now, and one asked for what it
// lacks keeps nothing of the ask. The layout and the step of the test before: node 3 answers that it is at the step, its
// part not made; no ask waits with it for what it will do: the part is asked of shard 3's nodes each in its turn, and
// the sum looked for too. Node 7 says its step is made, so it holds the sum: the sum is asked of it
TEST(node_asks_not_kept)
{
	OneNode o(block_layout(2, 2, 9, 1), 2, with(&Settings::asks_kept, 0));
	const RequestId a{ 9, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::partial({ o.compute.epoch, 1, version, 0 }, head_round, std::vector<char>(8, 'm'), 8));
	o.piece(part_name(a, 0, head_round, 0), std::vector<char>(8, 'x'));
	o.piece(part_name(a, 1, head_round, 0), std::vector<char>(8, 'y'));
	const Name part = part_name(a, 3, head_round, 0), sum = sum_name(a, 1, head_round, 0);
	auto says = [&](int from, const LaneRecord &rec, const std::vector<Ask> &asks = {}) {
		Datagram d;
		d.from = from;
		d.stamp = Stamp{ Life{ 1, (uint32_t)from }, o.t += 1000000 };
		d.echo = Stamp{ Life{ 1, 1 }, o.t };
		d.self.shard = 3;
		d.self.loaded = true;
		d.self.coordinator = o.coordinator;
		d.sections.resize(1);
		d.sections[0].lane = 0;
		d.sections[0].told.admission = Admission{ 1, a };
		d.sections[0].rec = rec;
		d.asks = asks;
		d.asking = !asks.empty();
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
	};
	LaneRecord at_the_step, past_it;
	at_the_step.prompt = past_it.prompt = true;
	at_the_step.cache = EMPTY;
	at_the_step.step = 0;
	at_the_step.handed = true;
	past_it.cache = 0;
	says(3, at_the_step);
	// the part is asked of the shard's nodes each in its turn: of node 7, which may hold it, and of node 3 again at its
	// turn, no sooner for what it says it will make. The sum is looked for too
	std::map<int, int> part_of, sum_of;
	for (int k = 0; k < 8; k++) {
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		for (int x = 0; x < 9; x++) {
			part_of[x] += o.net.asked(x, part);
			sum_of[x] += o.net.asked(x, sum);
		}
	}
	CHECK(part_of[7] >= 1 && part_of[3] >= 1 && part_of[3] <= part_of[7], std::format("the part asked of 3 {} times, of 7 {}", part_of[3], part_of[7]));
	CHECK(sum_of[3] + sum_of[6] + sum_of[7] + sum_of[8] >= 1);
	says(7, past_it);
	o.net.sent.clear();
	o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	CHECK(o.net.asked(7, sum) && !o.net.asked(3, part) && !o.net.asked(7, part));
	// asked for a value it is to make and has not yet (what its stage hands on of step 1), it keeps nothing of the ask:
	// made later, the value goes to no one that did not ask again
	o.net.sent.clear();
	says(7, past_it, { Ask{ handed_name(a, 1, 1), 0, 0 } });
	o.piece(sum, std::vector<char>(8, 's'));
	bool gave = false;
	for (const auto &[to, d] : o.net.sent)
		gave = gave || (d.piece && d.piece->name == handed_name(a, 1, 1));
	CHECK(!gave);
}

// Asked once (Settings::asked_once): node 2, on shard 2 of stage 1, lacks what stage 0 hands on of step 0 and shard 0's
// and shard 1's parts of the handoff; by the layout it takes the first two of node 0 and the third of node 1, which are
// to make them. It asks each by name. That a node heard its ask says nothing: node 0 says it keeps neither, and both are
// said again. Once each says that it keeps them, they wait there: not said again an answer's time later, as they are
// without the setting. Shard 0's part come and an answer's time gone by, the two made with it are late: asked for again,
// each time. And each is said again once a poll period all the same
TEST(node_asks_once)
{
	const RequestId a{ 9, 1 };
	const Name hidden = handed_name(a, 0, 0), part0 = part_name(a, 0, handoff_round, 0), part1 = part_name(a, 1, handoff_round, 0);
	// a node answers: it is at the step, nothing made yet (or past it: made), and of what it was asked, that it keeps
	// the ask or not
	auto says = [&](OneNode &o, int from, int shard, const std::vector<std::pair<Name, bool>> &kept, uint32_t life = 1, bool made = false) {
		Datagram d;
		d.from = from;
		d.stamp = Stamp{ Life{ life, (uint32_t)from + 2 }, o.t += 1000000 };
		d.echo = o.net.last.at(from);
		d.self.shard = shard;
		d.self.loaded = true;
		d.self.coordinator = o.coordinator;
		d.sections.resize(1);
		d.sections[0].lane = 0;
		d.sections[0].told.admission = Admission{ 1, a };
		d.sections[0].rec.prompt = true;
		d.sections[0].rec.cache = made ? 0 : EMPTY;
		d.sections[0].rec.step = made ? NONE : 0;
		for (const auto &[n, k] : kept)
			d.answers.push_back(Answer{ n, false, 0, false, k });
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
	};
	auto asks = [&](OneNode &o, double ms) {
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(ms), Due{});
	};
	auto begin = [&](OneNode &o) {
		o.said.sections[0].told.admission = Admission{ 1, a };
		o.hears();
		o.net.sent.clear();
		o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
		CHECK(o.net.asked(0, hidden) && o.net.asked(0, part0) && o.net.asked(1, part1));
	};
	for (int once : { 1, 0 }) {
		OneNode o(block_layout(2, 2, 9, 1), 2, with(&Settings::asked_once, once));
		begin(o);
		says(o, 0, 0, { { hidden, false }, { part0, false } });
		says(o, 1, 1, { { part1, true } });
		asks(o, o.set.ask_again_ms);
		if (!once) {
			CHECK(o.net.asked(0, hidden) && o.net.asked(0, part0) && o.net.asked(1, part1));
			continue;
		}
		CHECK(o.net.asked(0, hidden) && o.net.asked(0, part0) && !o.net.asked(1, part1));
		says(o, 0, 0, { { hidden, true }, { part0, true } });
		asks(o, o.set.ask_again_ms);
		CHECK(!o.net.asked(0, hidden) && !o.net.asked(0, part0) && !o.net.asked(1, part1));
		// the part of shard 0 comes: what was made with it is late an answer's time after, and asked for each time then
		o.piece(part0, std::vector<char>(8, 'p'));
		asks(o, o.set.tick_ms);
		CHECK(!o.net.asked(0, hidden) && !o.net.asked(1, part1));
		asks(o, o.set.ask_again_ms);
		CHECK(o.net.asked(0, hidden) && o.net.asked(1, part1) && !o.net.asked(0, part0));
		says(o, 0, 0, { { hidden, true } });
		says(o, 1, 1, { { part1, true } });
		asks(o, o.set.ask_again_ms);
		CHECK(o.net.asked(0, hidden) && o.net.asked(1, part1));
	}
	// that it keeps the ask is so of the life it said it in, and no longer than it is to make the value: a node that made
	// it gave it, and what was lost of it is asked for
	for (const bool restarted : { true, false }) {
		OneNode o(block_layout(2, 2, 9, 1), 2);
		begin(o);
		says(o, 0, 0, { { hidden, true }, { part0, true } });
		says(o, 1, 1, { { part1, true } });
		asks(o, o.set.ask_again_ms);
		CHECK(!o.net.asked(0, hidden) && !o.net.asked(0, part0) && !o.net.asked(1, part1));
		says(o, 0, 0, {}, restarted ? 2 : 1, !restarted);
		asks(o, o.set.ask_again_ms);
		CHECK(o.net.asked(0, hidden) && o.net.asked(0, part0) && !o.net.asked(1, part1));
	}
	// not late: said again once a poll period
	OneNode o(block_layout(2, 2, 9, 1), 2);
	begin(o);
	int said = 0;
	for (int k = 0; k < 30; k++) {	// a second and a half, the node answering each time it is asked
		says(o, 0, 0, o.net.asked(0, hidden) ? std::vector<std::pair<Name, bool>>{ { hidden, true }, { part0, true } } : std::vector<std::pair<Name, bool>>{});
		asks(o, o.set.ask_again_ms);
		CHECK(o.net.asked(0, hidden) == o.net.asked(0, part0));
		said += o.net.asked(0, hidden);
	}
	CHECK(said >= 1 && said <= 3, std::format("said again {} times in {} ms", said, 30 * o.set.ask_again_ms));
}

// Its counterpart by the layout says nothing: it is asked for the value all the same, whichever other answers, and passed
// an answer's time after; the next is asked, and so on. Node 3 of the last stage's shard takes them of node 2 by the
// layout, and node 4 answers
TEST(node_passes_a_counterpart_that_never_answered)
{
	OneNode o(block_layout(2, 1, 9, 1), 3);
	const RequestId a{ 9, 1 };
	const Name n = handed_name(a, 0, 0), then = handed_name(a, 0, 1);
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.net.sent.clear();
	o.piece(request_name(a), encode_request(Request{ a, 16, 8, std::vector<int32_t>(16, 11) }));
	const auto asked = [&](const Name &m) {
		std::vector<int> out;
		for (int x : { 0, 2, 4, 6 })
			if (o.net.asked(x, m))
				out.push_back(x);
		return out;
	};
	CHECK(asked(n) == (std::vector<int>{ 2 }));
	std::vector<int> first;
	for (int k = 0; k < 2; k++) {
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		first = asked(n);
		CHECK(first.size() == 1 && first[0] != 2);
	}
	OneNode p(block_layout(2, 1, 9, 1), 3);
	p.said.sections[0].told.admission = Admission{ 1, a };
	p.hears();
	Datagram d;	// node 4 is at the first step
	d.from = 4;
	d.stamp = Stamp{ Life{ 1, 6 }, p.t += 1000000 };
	d.echo = Stamp{ p.node.evidence().life, p.t - 500 };
	d.self.shard = 0;
	d.self.loaded = true;
	d.self.coordinator = p.coordinator;
	d.sections.resize(1);
	d.sections[0].lane = 0;
	d.sections[0].told.admission = Admission{ 1, a };
	d.sections[0].rec.prompt = true;
	d.sections[0].rec.step = 0;
	p.node.input(p.t, Arrived{ 4, encode(d, p.node.group) });
	p.net.sent.clear();
	p.piece(request_name(a), encode_request(Request{ a, 16, 8, std::vector<int32_t>(16, 11) }));
	CHECK(!p.net.asked(4, n) && !p.net.asked(4, then) && p.net.asked(2, n) && p.net.asked(2, then));
	p.net.sent.clear();
	p.node.input(p.t += ms_ns(p.set.ask_again_ms), Due{});
	CHECK(p.net.asked(4, n) && p.net.asked(4, then) && !p.net.asked(2, n) && !p.net.asked(2, then));
}

// A shard's ranges are asked at once of as many nodes as answer and hold them, and every node that may is asked whether it
// is there as the shard begins to be pulled: node 0, whose storage is empty, asks nodes 2, 4, 6 and 8 of its shard; those
// that answer are each asked for another range an answer's time after
TEST(node_pulls_of_all_that_hold_a_shard)
{
	OneNode o(block_layout(2, 1, 11, 1), 0, {}, {}, true, {}, 12 * Terms{}.range_bytes);
	o.hears();
	std::set<int> asked;
	for (const auto &[to, d] : o.net.sent)
		if (d.asking)
			asked.insert(to);
	for (int x : { 2, 4, 6, 8 })
		CHECK(asked.count(x) == 1, std::format("{}", x));
	for (int x : { 4, 6, 8 })
		o.answers(x, 0);
	o.net.sent.clear();
	o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	std::map<int, std::set<int32_t>> of;
	for (const auto &[to, d] : o.net.sent)
		for (const Ask &k : d.asks)
			if (k.name.kind == Kind::weights)
				of[to].insert(k.name.step);
	std::set<int32_t> at_once;
	for (const auto &[x, rs] : of) {
		CHECK(x == 4 || x == 6 || x == 8, std::format("{}", x));
		at_once.insert(rs.begin(), rs.end());
	}
	CHECK(at_once == (std::set<int32_t>{ 0, 1, 2 }) && of.size() >= 2);
}

// The one node that holds a shard's weights says it holds them not (its storage emptied since): the turn is over at once,
// and the next begins an answer's time after the node was asked, not at once
TEST(node_begins_a_turn_an_answers_time_after)
{
	OneNode o(block_layout(2, 1, 5, 1), 1, {}, {}, true);
	const Name w = weights_name(1, 0);
	const auto says = [&](const std::vector<Answer> &answers) {
		Datagram d;
		d.from = 3;
		d.stamp = Stamp{ Life{ 1, 7 }, o.t += 1000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 500 };
		d.self.shard = 1;
		d.self.loaded = true;
		d.self.coordinator = o.coordinator;
		d.answers = answers;
		o.node.input(o.t, Arrived{ 3, encode(d, o.node.group) });
	};
	o.hears();
	says({});
	o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	CHECK(o.net.asked(3, w));
	for (int k = 0; k < 3; k++) {
		o.net.sent.clear();
		says({ Answer{ w } });
		CHECK(!o.net.asked(3, w));
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		CHECK(o.net.asked(3, w));
	}
}

// What is only one more copy begins no new range while more is wanted that comes down in bulk: node 0, whose storage is
// to hold a shard's weights it is not on, asks for two ranges of them; once it lacks a checkpoint of that shard too, it
// asks on for those two and no third, though one of them came, until the checkpoint is there
TEST(node_asks_for_one_more_copy_when_nothing_else_comes)
{
	const Layout two = block_layout(2, 2, 9, 2);
	OneNode o(two, 0, {}, {}, false, {}, 8 * Terms{}.range_bytes);
	const int32_t q = *two.stores[0].begin() == 0 ? *two.stores[0].rbegin() : *two.stores[0].begin();
	const RequestId a{ 9, 1 };
	Told &told = o.said.sections[0].told;
	told.admission = Admission{ 1, a };
	told.watermark = 7;
	o.said.sections[0].rec.stored = { { q, 0 } };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 40, 8, { 11 } }));
	const auto ranges = [&] {
		std::map<int32_t, Class> out;
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &k : d.asks)
				if (k.name.kind == Kind::weights) {
					CHECK(k.name.at == q);
					out[k.name.step] = k.of;
				}
		for (int32_t x = 0; x < o.coordinator; x++)	// (the two on that shard are there)
			if (two.home(x) == q)
				o.answers(x, q);
		return out;
	};
	const auto comes = [&](int32_t r) {
		o.piece(weights_name(q, r), std::vector<char>(4, 'w'));
		o.node.input(o.t, Stored::range_written(weights_name(q, r)));
	};
	const std::map<int32_t, Class> first{ { 0, Class::spare }, { 1, Class::spare } }, second{ { 1, Class::spare }, { 2, Class::spare } }, third{ { 2, Class::spare }, { 3, Class::spare } };
	CHECK(ranges() == first);
	comes(0);
	CHECK(ranges() == second);
	told.completing = 0;
	o.hears();
	comes(1);
	CHECK(ranges() == (std::map<int32_t, Class>{ { 2, Class::spare } }));
	o.piece(snapshot_name(a, q, 0), std::vector<char>(4, 'k'));
	CHECK(ranges() == third);
}

// The first copy of a shard's weights goes before the others: node 4, its storage emptied, on shard 0 with nodes 0, 2, 6 and
// 8; node 1 has shard 0's weights besides its own shard's and gives them. Others of its shard have them: what it pulls is
// one more copy. None of them has, but nodes 0 and 2 are to pull them as well: one more copy. Those two gone, its is the
// first
TEST(node_pulls_the_first_copy_before_others)
{
	OneNode o(block_layout(2, 1, 11, 1), 4, {}, {}, true, {}, 12 * Terms{}.range_bytes);
	const auto pulls_as = [&] {	// the class of the ranges it asks for, a meeting period on
		o.answers(1, 1);
		o.meets();
		o.answers(1, 1);
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		std::set<Class> out;
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &k : d.asks)
				if (k.name.kind == Kind::weights)
					out.insert(k.of);
		return out;
	};
	OffLayout besides, none;
	besides.more = { 1 };
	none.lacks = 1;
	o.said.entries = { Listing{ 1, Life{ 1, 11 }, 1, 1, besides, {} } };
	o.hears();
	CHECK(pulls_as() == (std::set<Class>{ Class::spare }));
	o.said.entries.clear();
	for (int x : { 0, 2, 6, 8 })
		o.said.entries.push_back(Listing{ x, Life{ 1, (uint32_t)x + 10 }, 1, 0, none, {} });
	o.hears();
	CHECK(pulls_as() == (std::set<Class>{ Class::spare }));
	o.lose({ 0, 2 });
	CHECK(pulls_as() == (std::set<Class>{ Class::bulk }));
}

// A value's last window (Settings::last_window_once): what stage 0 hands on of step 0, four pieces, is asked for whole,
// one window. Half of it come, a window with more to come past it is asked on at once, the rest and as much again; this
// one has nothing past it: with the setting it is not asked for again then
TEST(node_asks_a_last_window_once)
{
	for (int once : { 0, 1 }) {
		OneNode o(block_layout(2, 1, 5, 1), 1, with(&Settings::last_window_once, once));
		const RequestId a{ 5, 1 };
		o.said.sections[0].told.admission = Admission{ 1, a };
		o.hears();
		o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
		const Name hidden = handed_name(a, 0, 0);
		CHECK(o.net.asked(0, hidden));
		std::vector<char> bytes = handed(11, 'a');
		bytes.resize(4 * piece_bytes, 'a');
		auto asked_again = [&] {
			for (const auto &[to, d] : o.net.sent)
				for (const Ask &k : d.asks)
					if (k.name == hidden)
						return true;
			return false;
		};
		o.net.sent.clear();
		o.said.piece = piece_at(hidden, bytes, 0);
		o.hears();
		CHECK(!asked_again());
		o.said.piece = piece_at(hidden, bytes, piece_bytes);
		o.hears();
		o.said.piece.reset();
		CHECK(asked_again() == !once);
	}
}

// A run's parity (Piece::parity) taken: what stage 0 hands on of step 0, four pieces, the last a short one. With one
// piece of the run missing, that one is made of the parity and the others at once. With two missing the parity is kept,
// and makes the second once the first came. One whose pieces all came, or that is no run of the value, is of no use.
// A value of one piece is its parity
TEST(node_takes_a_parity)
{
	const RequestId a{ 5, 1 };
	const Name hidden = handed_name(a, 0, 0);
	const uint32_t P = piece_bytes;
	std::vector<char> bytes = handed(11, 'a');
	for (size_t k = bytes.size(); k < 3 * P + 100; k++)
		bytes.push_back((char)(k * 31 + k / 7));
	auto admitted = [&](OneNode &o) {
		o.said.sections[0].told.admission = Admission{ 1, a };
		o.hears();
	};
	auto comes = [&](OneNode &o, const Piece &p) {
		o.said.piece = p;
		o.hears();
		o.said.piece.reset();
	};
	auto whole = [&](const OneNode &o) {
		return o.compute.jobs.size() == 1 && o.compute.jobs[0].hidden == std::vector<char>(bytes.begin() + 8, bytes.end());
	};
	{	// one missing, whichever
		for (uint32_t lost = 0; lost < 4; lost++) {
			OneNode o;
			admitted(o);
			o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
			for (uint32_t k = 0; k < 4; k++)
				if (k != lost)
					comes(o, piece_at(hidden, bytes, k * P));
			CHECK(o.compute.jobs.empty());
			const uint64_t unused = o.unused();
			comes(o, parity_at(hidden, bytes, 0, 4));
			CHECK(whole(o) && o.unused() == unused, std::to_string(lost));
		}
	}
	{	// two missing: the parity waits for one of them
		OneNode o;
		admitted(o);
		o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
		comes(o, piece_at(hidden, bytes, 0));
		comes(o, piece_at(hidden, bytes, 3 * P));
		const uint64_t held = o.node.held_bytes(), unused = o.unused();
		comes(o, parity_at(hidden, bytes, 3 * P, 1));	// of a piece that came
		Piece bad = parity_at(hidden, bytes, 0, 4);
		bad.parity = 5;					// of more pieces than the value's
		comes(o, bad);
		CHECK(o.unused() == unused + 2 && o.node.held_bytes() == held && o.compute.jobs.empty());
		comes(o, parity_at(hidden, bytes, 0, 4));
		CHECK(o.unused() == unused + 2 && o.node.held_bytes() == held + P && o.compute.jobs.empty());
		comes(o, piece_at(hidden, bytes, 2 * P));
		CHECK(whole(o));
	}
	{	// the parities before their pieces, a run at a time: the later one is the one kept
		OneNode o;
		admitted(o);
		o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
		comes(o, parity_at(hidden, bytes, 0, 2));
		comes(o, piece_at(hidden, bytes, P));
		comes(o, parity_at(hidden, bytes, 2 * P, 2));
		CHECK(o.compute.jobs.empty());
		comes(o, piece_at(hidden, bytes, 3 * P));
		CHECK(whole(o));
	}
	{	// a value of one piece, the piece lost
		OneNode o;
		admitted(o);
		comes(o, parity_at(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }), 0, 1));
		CHECK(o.node.record(0).prompt && o.unused() == 0);
	}
}

// The pieces a node gives are followed by their parity (Settings::parity). Node 2, on the last stage, asked for what its
// stage hands on of step 0, four pieces: the four, then the parity of the four, which with three of them makes the
// fourth. Asked for the request, one piece: the piece, and the piece again. Without the setting, the pieces alone
TEST(node_gives_a_parity)
{
	const uint32_t P = piece_bytes;
	for (int parity : { 0, 1 }) {
		OneNode o(block_layout(2, 2, 9, 1), 2, with(&Settings::parity, parity));
		const RequestId a{ 9, 1 };
		const Name handed_on = handed_name(a, 1, 0);
		o.said.sections[0].told.admission = Admission{ 1, a };
		o.hears();
		o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
		o.piece(handed_name(a, 0, 0), handed(11, 'a'));
		CHECK(o.compute.jobs.size() == 1);
		if (o.compute.jobs.size() != 1)
			return;
		std::vector<char> made;
		for (size_t k = 0; k < 3 * P + 100 - 8; k++)
			made.push_back((char)(k * 29 + k / 5));
		std::vector<char> value = handed(11, 'a');
		value.resize(8);
		value.insert(value.end(), made.begin(), made.end());
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, std::move(made)));
		CHECK(o.node.has(0, handed_on));
		// node 3 asks, and takes what the node sends it by the ticks after
		auto asked = [&](const Name &n) {
			Datagram d;
			d.from = 3;
			d.stamp = Stamp{ Life{ 1, 3 }, o.t += 1000000 };
			d.echo = Stamp{ Life{ 1, 1 }, o.t };
			d.self.shard = 3;
			d.self.loaded = true;
			d.self.coordinator = o.coordinator;
			d.sections.resize(1);
			d.sections[0].lane = 0;
			d.sections[0].told.admission = Admission{ 1, a };
			d.sections[0].rec.prompt = true;
			d.asks = { Ask{ n, 0, 0 } };
			d.asking = true;
			o.net.sent.clear();
			o.node.input(o.t, Arrived{ 3, encode(d, o.node.group) });
			for (int k = 0; k < 4; k++)
				o.node.input(o.t += ms_ns(o.set.tick_ms), Due{});
			std::vector<Piece> got;
			for (const auto &[to, s] : o.net.sent)
				if (to == 3 && s.piece && s.piece->name == n)
					got.push_back(*s.piece);
			return got;
		};
		const std::vector<Piece> got = asked(handed_on);
		CHECK(got.size() == (size_t)(4 + parity), std::format("{} pieces", got.size()));
		for (uint32_t k = 0; k < 4 && k < got.size(); k++)
			CHECK(got[k] == piece_at(handed_on, value, k * P), std::to_string(k));
		if (parity && got.size() == 5) {
			CHECK(got[4] == parity_at(handed_on, value, 0, 4));
			std::vector<char> less = value;
			std::fill(less.begin() + 2 * P, less.begin() + 3 * P, 0);
			CHECK(restored(got[4], less, 2) == got[2].bytes);
		}
		const std::vector<char> request = encode_request(Request{ a, 4, 8, { 11 } });
		const std::vector<Piece> one = asked(request_name(a));
		CHECK(one.size() == (size_t)(1 + parity), std::format("{} pieces", one.size()));
		if (one.size() == (size_t)(1 + parity)) {
			CHECK(one[0] == piece_at(request_name(a), request, 0));
			CHECK(!parity || (one[1].parity == 1 && one[1].bytes == request && one[1] == parity_at(request_name(a), request, 0, 1)));
		}
	}
}

// What a node made with a KV cache stays with it when the KV cache goes (the spec's Assign leaves a node its values),
// and its record goes on telling it (LaneRecord::made), so that the coordinator counts it as held and who lacks it asks
// this node. Node 1, on the last stage, made step 0; its compute side then loses the KV cache. Of an attempt after,
// nothing of it is told: its values are made again
TEST(node_tells_what_it_made_before)
{
	OneNode o;
	const RequestId a{ 5, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, StepResult{ true, 33 }));
	CHECK(o.node.record(0).cache == 0 && o.node.record(0).made.empty());
	o.node.input(o.t, Computed::kv_cache_lost({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version }));
	CHECK(o.node.record(0).cache != 0 && o.node.record(0).made == (std::vector<Made>{ Made{ 1, EMPTY, 0 } }));
	// what it tells others carries it
	o.net.sent.clear();
	o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	CHECK(!o.net.sent.empty() && !o.net.sent.back().second.sections.empty() && o.net.sent.back().second.sections[0].rec.made.size() == 1);
	o.said.sections[0].told.attempt = Attempt{ 1, EMPTY };
	o.hears();
	CHECK(o.node.record(0).made.empty());
}

// A step's values are in memory while the step goes on, and in its stage's log from then on (Graph::kept): with its KV
// cache lost, and on another shard. Node 6, on stage 2 of four, made step 0 of what stage 1 handed it and loses the KV
// cache: it reads what step 0 took of its log again. Node 2 of its shard answers it is on it, so that it may leave, and
// shard 0 is left with no node: it goes there. Its memory holds nothing of stage 2's steps, and what it made there it says
// it holds still, and gives of its log
TEST(node_keeps_a_steps_values_in_its_log)
{
	OneNode o(block_layout(4, 1, 9, 1), 6);
	const RequestId a{ 5, 1 };
	o.said.sections[0].told.admission = Admission{ 1, a };
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.piece(handed_name(a, 1, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	const Name in = handed_name(a, 1, 0), out = handed_name(a, 2, 0);
	const LogId log{ a, 2 };
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	CHECK(o.node.has(0, in) && o.node.has(0, out));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, 0 }, StepResult{}));
	CHECK(!o.node.has(0, in) && !o.node.has(0, out) && o.storage.log_reads.empty());
	CHECK(o.storage.logged == (std::vector<std::pair<LogId, Name>>{ { log, in }, { log, out } }));
	o.node.input(o.t, Computed::kv_cache_lost({ o.compute.epoch, 1, version }));
	CHECK(o.storage.log_reads == (std::vector<std::pair<LogId, Name>>{ { log, in } }));
	o.node.input(o.t, Stored::log_read(log, in, true, handed(11, 'a')));
	CHECK(o.node.has(0, in) && !o.node.has(0, out));
	Datagram mate;
	mate.from = 2;
	mate.stamp = Stamp{ Life{ 1, 2 }, o.t += 1000000 };
	mate.echo = Stamp{ Life{ 1, 1 }, o.t };
	mate.self.shard = 2;
	mate.self.loaded = true;
	mate.self.coordinator = o.coordinator;
	mate.sections.resize(1);
	mate.sections[0].lane = 0;
	mate.sections[0].told.admission = Admission{ 1, a };
	mate.sections[0].rec.prompt = true;
	mate.sections[0].rec.cache = 0;
	o.node.input(o.t, Arrived{ 2, encode(mate, o.node.group) });
	o.lose({ 0, 4, 5, 7 });
	CHECK(o.node.shard() == 0 && o.node.counts().moves == 1);
	CHECK(!o.node.has(0, in) && !o.node.has(0, out) && o.node.record(0).made == (std::vector<Made>{ Made{ 2, EMPTY, 0 } }));
	o.said.asks = { Ask{ out, 0, 0 } };
	o.hears();
	CHECK(o.storage.log_reads.size() == 2 && o.storage.log_reads.back().second == out);
	// its entry in the roster has it asked for stage 2's: by the log its storage holds, whatever its process has made.
	// Another process of it, on its home shard, has the same: of a log with a shard's own part of the handoff that
	// shard, of one with none the stage's first; of its own stage's log nothing, whose nodes are asked anyway
	CHECK(o.node.roster().entry(6)->left == std::vector<int32_t>{} && o.node.roster().entry(6)->shard == 0);
	const Layout two = block_layout(3, 2, 13, 1);
	OneNode p(two, 6, {}, {}, false,
		  { StoredLog{ LogId{ a, 0 }, { handed_name(a, 0, 0) } }, StoredLog{ LogId{ a, 1 }, { handed_name(a, 0, 0), part_name(a, 3, handoff_round, 0) } },
		    StoredLog{ LogId{ a, 2 }, { handed_name(a, 1, 0) } } });
	p.hears();
	CHECK(p.node.roster().entry(6) && p.node.roster().entry(6)->left == (std::vector<int32_t>{ 3, 4 }));
}

// What a node holds of the protocol's at most (Node::held_most): pinned on a small case, so that a change of the
// reckoning is seen; and how each bound goes with what it follows from.
TEST(memory_bounds)
{
	const Layout l = block_layout(2, 2, 8, 1);	// two shards a stage, four shards
	const Settings s;				// chunks of 8 tokens; a link down five times the link up
	// the steps whose values it holds whole: the one it computes and the next, two before it not written yet, and the
	// five it fills its log with at once
	const uint64_t steps = steps_asked_ahead + steps_unwritten_most + 5;
	CHECK(steps == 9);
	ValueBytes b;
	b.sums = 100;
	b.allreduces = 2;
	b.ple_sum = 10;
	b.partial_most = 50;
	b.hand = 200;
	b.handoff = 300;
	// the account by the settings' terms and timetable, a step of the settings' chunk
	auto held = [&](const Layout &lay, const Settings &x, uint64_t checkpoint) { return Node::held_most(lay, terms_of(x, {}), timing_of(x), x.chunk_len, b, checkpoint); };
	auto values = [&](const Layout &lay, const Settings &x) { return held(lay, x, 1000).values; };
	auto serves = [&](const Settings &x, uint64_t checkpoint) { return held(l, x, checkpoint).serving; };
	auto checkpoints = [&](const Layout &lay, const Settings &x) { return held(lay, x, 1000).checkpoints; };
	auto tables = [&](const Layout &lay, const Settings &x) { return held(lay, x, 1000).tables; };
	const RequestValues v = values(l, s);
	CHECK(v.kept_layer == steps * (8 * 100 + 2 * value_held) && v.kept_ple == steps * (8 * 10 + value_held));
	CHECK(v.kept == steps * (8 * (2 * 200 + 2 * 300) + 4 + 6 * value_held));
	CHECK(v.flight_layer == 8 * 100 + 2 * value_held && v.flight_ple == 8 * 10 + value_held);
	// the stage before's two parts of its handoff outweigh the other shard's part of an all-reduce; of each value that
	// comes, a parity kept: a piece's bytes
	CHECK(v.flight == 2 * 8 * 300 + 2 * 8 * 50 + 3 * 2 * (value_held + piece_bytes) + 2 * 4 * 8 + 2 * (value_held + piece_bytes));
	CHECK(v.of_stage(10, true) == 10 * (v.kept_layer + v.flight_layer) + v.kept_ple + v.flight_ple + v.kept + v.flight + v.run &&
	      v.of_stage(10, false) == v.of_stage(10, true) - v.kept_ple - v.flight_ple);
	// the request and a token a position, as it came and as it is read; no more with a longer chunk
	CHECK(v.run == (uint64_t)s.n_ctx * (2 * 4 + 4 + value_held + token_held) + 2 * value_held);
	// one step whole, as its log has it
	const RequestValues step = step_values(l, 8, b);
	CHECK(steps * step.kept == v.kept && steps * step.kept_layer == v.kept_layer && step.flight == 0 && step.run == 0);
	// a link down that takes more givers at once fills its log with as many more steps; one shard a stage: no other
	// shard's parts, no handoff
	Settings more = s;
	more.down_mbit = 200;
	CHECK(values(l, more).kept == (steps + 5) * step.kept && values(l, more).flight == v.flight);
	const RequestValues one = values(block_layout(2, 1, 4, 1), s);
	CHECK(one.flight == 2 * 2 * 8 + 2 * (value_held + piece_bytes) && one.kept == steps * (8 * 2 * 200 + 4 + 6 * value_held));
	// what it reads of its storage for others: three ranges of the weights (two, and one read as one more copy); of its
	// logs, as many bytes as two for what a step waits for, and as two for what a log is filled with
	const uint64_t reads = 7 * (1024 * 1024 + value_held);
	CHECK(WeightsExchange::read_most(terms_of(s, {})) + LogsExchange::read_most(terms_of(s, {})) == reads);
	// what it serves: that, a checkpoint, the outbox's windows (its stage's others and the next stage's, a puller)
	const uint64_t serving = serves(s, 1000);
	CHECK(serves(s, 2000) == serving + 1000 && serving > reads + 9 * 64 * 1024);
	Settings wide = s;
	wide.up_mbit = 40;	// twice the link up: twice the window
	CHECK(serves(wide, 1000) > serving + 5 * 64 * 1024);
	// what it pulls: the ranges of five givers on their way (a link down five times the link up) and one more waiting
	// to be written while one is (Residence::unwritten_most); a link down ten times the link up, five more
	CHECK(held(l, s, 1000).pulled == 6 * (1024 * 1024 + value_held));
	Settings wider = s;
	wider.down_mbit = 200;
	CHECK(held(l, wider, 1000).pulled == 11 * (1024 * 1024 + value_held));
	// ... and which of them are written, a bit a range of the largest whole: a stage's tables of 3 GiB, 3072 ranges
	ModelShape big(1);
	big.stages[0].tables_bytes = 3ull << 30;
	CHECK(Residence::held_most(terms_of(s, big)) == 6 * (1024 * 1024 + value_held) + 3072 / 8);
	CHECK(checkpoints(l, s) == 4000 && checkpoints(block_layout(2, 2, 8, 2), s) == 5000);
	// two requests at once: each its values, what it serves and its checkpoints; what the process reads of its storage for
	// others, for both
	Settings two = s;
	two.requests_at_once = 2;
	const RequestValues v2 = values(l, two);
	CHECK(v2.kept == 2 * v.kept && v2.flight_layer == 2 * v.flight_layer && v2.of_stage(10, true) == 2 * v.of_stage(10, true));
	CHECK(serves(two, 1000) == 2 * serving - reads && checkpoints(l, two) == 8000);
	CHECK(tables(l, two) > tables(l, s));
	// its tables: with the nodes, and with its link up (the pieces it gave in a timeout)
	CHECK(tables(block_layout(2, 2, 16, 1), s) > tables(l, s));
	Settings fast = s;
	fast.up_mbit = 100;
	CHECK(tables(l, fast) > tables(l, s));
	// of each node, what the graph's tables and the coordinators heard keep: each says its own
	CHECK(Graph::node_held + Peers::coordinator_held == 4 * 48 + 7 * 4 + 2 * 24 + 2 * 28);
}

// A coordinator takes in a request that waits as it hears of it, and admits it with what else it decides, once a poll
// period: with every node heard and the request whole, no datagram and no tick between admits it, for whether every node
// is accounted for is looked at node by node. Node 4 of five, two stages of one shard; the others answer every tick
TEST(node_admits_once_a_poll_period)
{
	OneNode o(block_layout(2, 1, 5, 1), 4);
	const RequestId a{ 5, 1 };
	uint64_t period_at = o.t;
	Told waits;
	waits.admission.request = a;
	auto says = [&](int from, const Told &told, std::optional<Piece> piece = std::nullopt) {
		Datagram d;
		d.from = from;
		d.stamp = Stamp{ Life{ 1, (uint32_t)from + 1 }, o.t };
		if (auto it = o.net.last.find(from); it != o.net.last.end())
			d.echo = it->second;
		if (from < o.layout.N) {
			d.self.shard = from % o.layout.S;
			d.self.loaded = true;
		}
		d.sections.push_back(Section{ from < o.layout.N ? (uint8_t)0 : no_lane, told, {} });
		d.piece = std::move(piece);
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
	};
	// a tick, then every node's answer: whether the tick was a poll period's
	auto tick = [&] {
		o.node.input(o.t += o.node.tick_ns(), Due{});
		const bool period = o.t - period_at >= o.node.times.poll;
		if (period)
			period_at = o.t;
		for (int x = 0; x < 4; x++)
			if (o.net.last.count(x))
				says(x, Told{});
		return period;
	};
	for (int k = 0; k < 1000 && !(o.node.role() && o.node.evidence().settled_on(0, 4, o.t)); k++)
		tick();
	CHECK(o.node.role() && o.node.evidence().settled_on(0, 4, o.t));
	for (int k = 0; k < 1000 && !tick(); k++) {
	}
	// it waits: asked for at once; then it is whole, and its requester heard
	says(5, waits);
	CHECK(o.net.asked(5, request_name(a)));
	says(5, waits, piece_at(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }), 0));
	CHECK(o.node.counts().admissions == 0);
	bool period = false;
	for (int k = 0; k < 1000 && !period; k++) {
		period = tick();
		CHECK(o.node.counts().admissions == (period ? 1u : 0u));
	}
	CHECK(period && o.node.told(0).live() && o.node.told(0).request() == a && o.node.record(0).prompt);
}

// A node's entry in the roster is what it says of itself: none while it is as the layout has it; gone to another shard,
// one that says so, told to whoever answers it. It meets every other node in its turn, a poll period each: those of the
// other stage too, which nothing else has it ask. And an entry of itself that another keeps, of a life not earlier than
// its own: its storage was wiped, and it takes the incarnation after. Node 3 of five, on shard 1 with node 1, which
// answers it is on it before the node goes
TEST(node_keeps_its_entry_and_meets_the_others)
{
	OneNode o(block_layout(2, 1, 5, 1), 3);
	const auto hears = [&](bool asking) {	// the coordinator, which heard the node's last datagram to it
		if (auto it = o.net.last.find(o.coordinator); it != o.net.last.end())
			o.said.echo = it->second;
		o.said.asking = asking;
		o.hears();
	};
	hears(true);
	CHECK(!o.node.roster().listed() && o.node.roster().digest() == 0 && o.net.sent.back().first == o.coordinator && o.net.sent.back().second.roster == 0);
	std::set<int> asked;
	for (int k = 0; k < 5 * 40; k++) {	// five poll periods of ticks, the coordinator heard in each
		o.net.sent.clear();
		o.node.input(o.t += o.node.tick_ns(), Due{});
		for (const auto &[to, d] : o.net.sent)
			if (d.asking && d.asks.empty())
				asked.insert(to);
		if (k % 40 == 0)
			hears(false);
	}
	CHECK(asked.count(0) && asked.count(1) && asked.count(2) && !asked.count(3));
	// it goes to shard 0, left with no node: its entry says so, and is told to the coordinator
	o.answers(1, 1);
	o.net.sent.clear();
	o.lose({ 0, 2 });
	const Listing *own = o.node.roster().entry(3);
	CHECK(o.node.shard() == 0 && o.node.roster().listed() && own && own->shard == 0 && own->seq == 1 && own->life == (Life{ 1, 1 }));
	CHECK(std::any_of(o.net.sent.begin(), o.net.sent.end(), [&](const auto &s) {
		return s.first == o.coordinator && std::find(s.second.entries.begin(), s.second.entries.end(), *own) != s.second.entries.end();
	}));
	hears(true);
	CHECK(o.net.sent.back().first == o.coordinator && o.net.sent.back().second.roster == o.node.roster().digest());
	// the coordinator keeps an entry of the node of incarnation 5: the node's storage was wiped since
	o.said.entries = { Listing{ 3, Life{ 5, 9 }, 3, 1, {}, {} } };
	hears(false);
	CHECK(o.node.evidence().life == (Life{ 6, 1 }) && o.node.roster().entry(3)->life == (Life{ 6, 1 }) && o.node.roster().entry(3)->shard == 0);
}
