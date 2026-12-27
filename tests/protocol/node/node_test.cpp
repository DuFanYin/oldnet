// Tests of a node (protocol/node/node.h) alone, fed datagrams by hand: it takes the values of the request in its lane and of
// no other, whatever comes late; a lane's next request finds nothing of the one before, on it or on its compute side.
// A sum it lacks is asked of a node that holds it before a part of it that is only to be made. With asks not kept, a value
// is asked of the nodes that may hold it, each in its turn. Asked once, an ask left with the node that is to make the
// value is said again only with something new, once a poll period, or once the value is late.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "protocol/base/bytes.h"
#include "protocol/base/formats.h"
#include "protocol/node/node.h"
#include "tests/check.h"

using namespace protocol;

namespace {

// a datagram as a test has it: one that says, or (piece) one of a piece alone, which says nothing
struct Said : Datagram {
	std::optional<Piece> piece;
};

struct Net : NodeNetwork {
	std::vector<std::pair<int, Said>> sent;
	std::map<int, Stamp> last;	// the stamp of the last datagram sent to each that says something
	uint32_t group = 0;	// the node's
	void send(int to, std::vector<char> &&bytes) override
	{
		Said d;
		if (Piece p; decode_piece(bytes, group, p))
			d.piece = std::move(p);
		else {
			decode(bytes, group, d);
			last[to] = d.stamp;
		}
		sent.emplace_back(to, d);
	}
	// whether it asked node `of` about itself (a datagram that asks, with no ask for a value)
	bool asked_about_itself(int of) const
	{
		return std::any_of(sent.begin(), sent.end(), [&](const auto &s) { return s.first == of && !s.second.piece && s.second.asking; });
	}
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
	void load(int, uint32_t load_epoch) override { epoch = load_epoch; }
};

// what a node asked of its storage
struct Store : NodeStorage {
	std::vector<Name> written, held, reads;	// the ranges it wrote; what it holds whole since; the ranges it was to read
	std::vector<std::pair<int, int32_t>> rows;	// the rows it was to read: the stage, the step
	void range_read(const Name &range, uint64_t, size_t) override { reads.push_back(range); }
	void range_write(const Name &range, uint64_t, std::vector<char> &&) override { written.push_back(range); }
	void stored(const Name &whole) override { held.push_back(whole); }
	void rows_read(uint32_t, int g, int32_t step, int, std::vector<int32_t> &&) override { rows.emplace_back(g, step); }
	std::vector<std::pair<LogId, Name>> logged, log_reads;	// the values put to its logs, and read; the logs dropped
	std::vector<LogId> logs_dropped;
	std::vector<Name> headed, header_reads;			// ... to its headers, and read; the headers dropped
	std::map<Name, std::vector<char>> in_headers;		// ... and what was put there, as it is read
	std::vector<RequestId> headers_dropped;
	std::vector<RequestMark> marked;			// the requests' marks put
	void mark_put(const RequestMark &m) override { marked.push_back(m); }
	void log_put(const LogId &id, const Name &n, std::shared_ptr<const std::vector<char>> bytes) override
	{
		if (of_header(id)) {
			headed.push_back(n);
			in_headers[n] = *bytes;
		} else
			logged.emplace_back(id, n);
	}
	void log_read(const LogId &id, const Name &n, bool) override
	{
		if (of_header(id))
			header_reads.push_back(n);
		else
			log_reads.emplace_back(id, n);
	}
	void log_drop(const LogId &id) override
	{
		if (of_header(id))
			headers_dropped.push_back(id.request);
		else
			logs_dropped.push_back(id);
	}
	std::vector<StoredLog> found;	// the logs it held as the process started, and the requests' marks
	std::vector<RequestMark> marks;
	std::vector<StoredLog> logs_held() const override { return found; }
	std::vector<RequestMark> marks_held() const override { return marks; }
	int restarts = 0;	// the times it was to be emptied, and the process started again
	void restart_emptied() override { restarts++; }
};

// the model's shape the tests' nodes are given: a step waits at no all-reduce but the handoff's and the head's (or at so
// many of its own stage's before them: own_rounds, eight bytes each added), whose partial sums are of no bytes a token; no
// rows' history; a shard's weights one byte, one range (or so many bytes), and a stage's tables one byte
size_t own_rounds = 0;
ModelShape shape_of(const Layout &l, uint64_t shard_bytes = 1)
{
	ModelShape m(l.G);
	for (int g = 0; g < l.G; g++) {
		m.stages[(size_t)g].shard_bytes = shard_bytes;
		m.stages[(size_t)g].tables_bytes = l.reads_tables(g) ? 1 : 0;
		m.stages[(size_t)g].allreduces.assign(own_rounds, AllreduceBytes{ 0, 8 });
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

// in d its sender says that it computes request r
void computes(Datagram &d, const RequestId &r)
{
	d.section.request = r;
	d.requests = { RequestSaid{ r, 0 } };
	d.next = std::max(d.next, r.number + 1);
}
// what says that r ended: its requester's next number, of which there is no request
RequestSaid ended(const RequestId &r) { return { { r.requester, r.number + 1 } }; }

// two stages of one shard, five nodes, requesters from 5 on; node 1 on the last stage; node 4, the last, the one that
// speaks to it. Or another layout, the node on its home shard, the last node the one that speaks
struct OneNode {
	const Layout layout;
	const int last;
	Settings set;
	Net net;
	Compute compute;
	Store storage;
	Node node;
	uint64_t t = 1000000;
	Said said;		// what the last node says; and a piece it gives after, alone in its datagram

	// emptied: its storage holds nothing (else its home shard's weights and the tables the layout has it hold, loaded); logs:
	// those its storage holds, with the headers of their requests, each of four tokens and not ended
	explicit OneNode(const Layout &of = block_layout(2, 1, 5, 1), int id = 1, const Settings &s = {}, bool emptied = false,
			 const std::vector<StoredLog> &logs = {}, uint64_t shard_bytes = 1)
		: layout(of), last(of.N - 1), set(verified(s)), node{ layout, shape_of(layout, shard_bytes), set, id, net, compute, storage }
	{
		net.group = node.group;
		storage.found = logs;
		for (const StoredLog &l : logs)
			if (const RequestId &r = l.id.request; storage.marks.empty() || storage.marks.back().request != r) {
				storage.found.push_back(StoredLog{ header_log(r), { request_name(r) } });
				storage.marks.push_back(RequestMark{ r, 0, 4 });
			}
		if (emptied)
			node.start(t, Life{ 1, 1 }, {}, {});
		else {
			node.start(t, Life{ 1, 1 }, { id % layout.S }, layout.tables_held(id));
			node.input(t, Computed::loaded(compute.epoch, true));
		}
		said.from = last;
		said.section.rec.prompt = true;
	}
	void hears()
	{
		said.stamp = Stamp{ Life{ 1, 4 }, t += 1000000 };
		node.input(t, Arrived{ last, encode(said, node.group) });
		if (said.piece)
			node.input(t, Arrived{ last, encode_piece(*said.piece, last, node.group) });
		reads_headers();
	}
	// its storage gives what it was to read of the headers put there
	void reads_headers()
	{
		for (; headers_read < storage.header_reads.size(); headers_read++) {
			const Name n = storage.header_reads[headers_read];
			if (const auto b = storage.in_headers.find(n); b != storage.in_headers.end())
				node.input(t, Stored::log_read(header_log(n.request), n, true, std::vector<char>(b->second)));
		}
	}
	size_t headers_read = 0;
	// The last node says that it computes request q, and gives the request itself: the node computes it from here on, if
	// it is the first
	void begins(const Request &q)
	{
		computes(said, q.id);
		hears();
		piece(request_name(q.id), encode_request(q));
	}
	// ... or once none there said for a timeout that it has every token of q, with a KV cache of a later one to drop for it
	void goes_to(const Request &q)
	{
		begins(q);
		node.input(t += node.times.timeout, Due{});
		reads_headers();
	}
	// node x says it is on shard q, echoing what the node sent last
	void answers(int x, int32_t q)
	{
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, t += 1000000 };
		d.echo = Stamp{ node.evidence().life, t - 1 };
		d.self.shard = q;
		node.input(t, Arrived{ x, encode(d, node.group) });
	}
	// a meeting period on: the node looks who is with it on its shard, and for a shard with no node
	void meets() { node.input(t += node.times.meet, Due{}); }
	// These nodes are gone: for a timeout nobody has known one of them alive, as the last node, heard a tick after
	// another, tells the node (the others are); the last node itself is on no shard by its entry
	void lose(const std::set<int> &nodes)
	{
		said.ago.assign((size_t)layout.N, 0);
		for (int x : nodes)
			said.ago[(size_t)x] = ago_unknown;
		said.entries = { Listing{ last, Life{ 1, 4 }, 1, -1, {}, {} } };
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
	// its storage has written what was put to its headers and its logs so far
	void writes()
	{
		for (; headers_written < storage.headed.size(); headers_written++)
			node.input(t, Stored::log_written(header_log(storage.headed[headers_written].request), storage.headed[headers_written]));
		for (; marks_written < storage.marked.size(); marks_written++)
			node.input(t, Stored::mark_written(storage.marked[marks_written]));
		for (; written < storage.logged.size(); written++)
			node.input(t, Stored::log_written(storage.logged[written].first, storage.logged[written].second));
	}
	size_t written = 0, headers_written = 0, marks_written = 0;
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

// Its state as one value (Node::state), and the events between two of them: a node started with nothing in its storage
// pulls its shard's weights, holds them, loads them; then computes a request, a step at a time.
TEST(node_state_follows_what_it_does)
{
	OneNode o(block_layout(2, 1, 5, 1), 1, {}, true);
	using Events = std::vector<NodeEvent>;
	const NodeEvent pulls{ "pulled", { { "shard", 1 }, { "done", 0 }, { "of", 1 } } }, pulled{ "pulled", { { "shard", 1 }, { "done", 1 }, { "of", 1 } } };
	const NodeEvent stores{ "stores", { { "shards", std::vector<int32_t>{ 1 } } } };
	const Events starts{ { "assigned", { { "shard", 1 }, { "was", -1 } } }, pulls }, holds{ pulled, stores }, loads{ { "ready", { { "shard", 1 } } } };
	const Events takes{ { "computes", { { "requester", 5 }, { "request", 2 } } } };
	NodeState was, s = o.node.state();
	const NodeState::Pull whole{ 1, 0, 1 };
	CHECK(s.shard == 1 && !s.loaded && s.stored.empty() && s.pull == whole && !s.request && s.kv_cache == 0);
	CHECK(events(was, s) == starts);
	was = s;
	o.weights_come(weights_name(1, 0));
	s = o.node.state();
	CHECK(s.stored.size() == 1 && s.stored[0] == 1 && !s.pull && !s.loaded);
	CHECK(events(was, s) == holds);
	was = s;
	o.node.input(o.t, Computed::loaded(o.compute.epoch, true));
	s = o.node.state();
	CHECK(s.loaded && events(was, s) == loads);
	was = s;
	const RequestId a{ 5, 2 };
	o.begins(Request{ a, 4, 8, { 11 } });
	s = o.node.state();
	CHECK(s.request == a && s.kv_cache != 0 && s.rec == o.node.record() && s.rec.cache == EMPTY);
	CHECK(events(was, s) == takes);
}

TEST(node_takes_its_lanes_requests)
{
	OneNode o;
	const RequestId a{ 5, 2 }, b{ 6, 1 };
	const std::vector<char> req_a = encode_request(Request{ a, 4, 8, { 11 } }), req_b = encode_request(Request{ b, 4, 8, { 22 } });
	// request a's name: it asks for the request itself of the last node, which says it has it, and computes nothing before
	computes(o.said, a);
	o.hears();
	CHECK(!o.node.request() && o.node.run_no() == 0 && o.net.asked(4, request_name(a)));
	// a request it heard of from no one: nowhere to go
	o.piece(request_name(b), req_b);
	CHECK(o.unused() == 1 && !o.node.request());
	o.piece(request_name(a), req_a);
	CHECK(o.unused() == 1 && o.node.request() == a && o.node.run_no() == 1 && o.node.record().prompt && o.node.record().cache == EMPTY);
	// step 0's input, asked of stage 0's nodes: b's of the same step is not a's
	o.piece(handed_name(b, 0, 0), handed(22, 'b'));
	CHECK(o.unused() == 2 && o.compute.jobs.empty());
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() == 1) {
		const StepJob &j = o.compute.jobs[0];
		CHECK(j.run.no == 1 && j.run.request == a && j.step == 0 && j.tokens == (std::vector<int32_t>{ 11 }) && j.hidden == std::vector<char>(4, 'a'));
	}
	// the step ends with the head's all-reduce, with one shard a stage too: the part of it that stage 0's shard makes is
	// asked for while the step runs, and while it is on its way its sum of no one
	CHECK(o.net.asked(0, part_name(a, 0, head_round, 0)) && !o.net.asked(3, sum_name(a, 1, head_round, 0)));

	// another before it, in the midst of its first step: its own run, from the start, at once
	computes(o.said, b);
	o.hears();
	CHECK(o.node.request() == a && o.node.run_no() == 1);	// (the request itself is still to come)
	o.piece(request_name(b), req_b);
	CHECK(o.node.request() == b && o.node.run_no() == 2 && o.compute.forgotten == (std::vector<uint32_t>{ 1 }));
	CHECK(o.node.record().tokens == 0 && o.node.record().log_to == LogTo{});
	// step 0's input, of stage 0's nodes (0, 2 and 4): it is asked of its counterpart among them (node 0: the first on
	// its shard, as this node is on its own), which by the layout is about to make it though it has not answered yet, there
	// being no other that answers and is to: at once. It says nothing in an answer's time: the next of them is asked. The
	// others are not asked for it (node 4, asked for a's request and then, b's turn its own, for b's, and not heard since, is
	// asked again twice as long after the second)
	CHECK(o.node.record().cache == EMPTY);
	CHECK(o.net.asked(4, request_name(b)));
	CHECK(o.net.asked(0, handed_name(b, 0, 0)) && !o.net.asked(2, handed_name(b, 0, 0)) && !o.net.asked(4, handed_name(b, 0, 0)));
	const size_t sent = o.net.sent.size();
	o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	CHECK(o.net.sent.size() == sent + 1 && o.net.asked(2, handed_name(b, 0, 0)) && !o.net.asked(4, handed_name(b, 0, 0)));
	// what comes late of a: its H(0, 0), of the name b now asks for but its request; its compute side's answer
	const uint64_t before = o.unused();
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, StepResult{ true, 44 }));
	CHECK(o.unused() == before + 1 && o.compute.jobs.size() == 1 && !o.node.has(token_name(b, 0)) && o.node.record().tokens == 0 && o.node.record().cache == EMPTY);
	// a said again by one that has not heard of b: b stays
	computes(o.said, a);
	o.hears();
	CHECK(o.node.request() == b && o.node.run_no() == 2);
	// b ended: it goes back to a, and b is not begun again, whoever still computes it
	o.said.requests = { ended(b) };
	o.hears();
	CHECK(o.node.request() == a && o.node.run_no() == 3 && o.compute.forgotten == (std::vector<uint32_t>{ 1, 2 }));
	computes(o.said, b);
	o.hears();
	CHECK(o.node.request() == a && o.node.run_no() == 3);
	// a ended too: it computes none, and nothing of either is kept
	o.said.requests = { ended(a) };
	o.hears();
	CHECK(!o.node.request() && o.node.run_no() == 0 && o.compute.forgotten == (std::vector<uint32_t>{ 1, 2, 3 }) && o.node.held_bytes() == 0);
}

// A request comes before the one its KV cache is of: the node goes on with that one for a timeout, in which it might hear
// that another has every token of the new one, then goes to the new one. Heard
// meanwhile of a node that is there, it stays; of one it takes as gone, whose word echoes nothing, it does not
TEST(node_keeps_its_kv_cache_for_a_timeout)
{
	const RequestId a{ 5, 2 }, b{ 6, 1 };
	enum class Whole { nowhere, at_one_there, at_one_gone };
	for (const Whole whole : { Whole::nowhere, Whole::at_one_there, Whole::at_one_gone }) {
		OneNode o;
		o.begins(Request{ a, 4, 8, { 11 } });
		o.piece(handed_name(a, 0, 0), handed(11, 'a'));
		o.node.input(o.t, Computed::done({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, StepResult{ true, 33 }));
		CHECK(o.node.record().cache == 0);
		if (whole == Whole::at_one_gone)
			o.lose({ 3 });
		CHECK(o.node.hearsay().gone(3, o.t) == (whole == Whole::at_one_gone));
		o.begins(Request{ b, 4, 8, { 22 } });
		const uint64_t came = o.t;
		CHECK(o.node.request() == a && o.node.requests().queued().size() == 2);
		if (whole != Whole::nowhere) {
			Datagram d;
			d.from = 3;
			d.stamp = Stamp{ Life{ 1, 13 }, o.t };
			d.self.shard = 1;
			d.requests = { RequestSaid{ b, 4 } };
			o.node.input(o.t, Arrived{ 3, encode(d, o.node.group) });
			CHECK(o.node.request() == a);
		}
		// (the last node goes on speaking: a node that hears no one takes no one as gone)
		while (o.t + 2 * o.node.tick_ns() < came + o.node.times.timeout) {
			o.node.input(o.t += o.node.tick_ns(), Due{});
			o.said.echo = Stamp{ o.node.evidence().life, o.t };
			o.hears();
		}
		o.node.input(o.t = came + o.node.times.timeout - 1, Due{});
		CHECK(o.node.request() == a && o.node.run_no() == 1 && o.node.record().cache == 0);
		o.node.input(o.t = came + o.node.times.timeout, Due{});
		CHECK(o.node.request() == (whole == Whole::at_one_there ? a : b));
	}
}

// A node taken as gone says it has every token of the request computed here, and echoes nothing: it sends and hears no one.
// It is as gone after that word as before, so the request is computed on; once a word of it echoes this node's, it counts,
// from that very word on
TEST(node_goes_by_no_word_of_a_node_that_is_gone)
{
	OneNode o;
	const RequestId a{ 5, 1 }, b{ 6, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, StepResult{ true, 33 }));
	o.begins(Request{ b, 4, 8, { 22 } });
	o.lose({ 3 });
	const auto says_whole = [&](const Stamp &echo) {
		Datagram d;
		d.from = 3;
		d.stamp = Stamp{ Life{ 1, 13 }, o.t += 1000000 };
		d.echo = echo;
		d.self.shard = 1;
		d.requests = { RequestSaid{ a, 4 } };
		o.node.input(o.t, Arrived{ 3, encode(d, o.node.group) });
	};
	says_whole({});
	CHECK(o.node.request() == a && o.node.run_no() == 1 && o.node.record().cache == 0 && o.compute.dropped.empty());
	says_whole(Stamp{ o.node.evidence().life, o.t });
	CHECK(o.node.request() == b && o.node.run_no() == 2);
}

// A requester says that it has every token of the request computed here: it is no node, so by its word none has them, and
// the KV cache is kept; a node that is there says the same, and the next request is gone to
TEST(node_goes_by_no_requester_that_a_request_is_whole)
{
	OneNode o;
	const RequestId a{ 5, 1 }, b{ 6, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, StepResult{ true, 33 }));
	o.begins(Request{ b, 4, 8, { 22 } });
	const auto says_whole = [&](int x) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t };
		if (o.layout.is_node(x))
			d.self.shard = x % o.layout.S;
		d.requests = { RequestSaid{ a, 4 } };
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
	};
	says_whole(a.requester);
	CHECK(o.node.request() == a && o.node.run_no() == 1 && o.node.record().cache == 0 && o.compute.dropped.empty());
	says_whole(3);
	CHECK(o.node.request() == b);
}

// What a node says of itself is heard before what it says of the requests, in one datagram: one that was gone, and is there
// by this very word, is a witness by it. Node 2 has every token of a request; so does node 3, which is gone still as it says
// so, then back; node 2 gone after that, the request is whole at node 3 still, and is not gone back to
TEST(node_hears_that_a_node_is_there_before_what_it_says_of_requests)
{
	OneNode o;
	const RequestId a{ 5, 1 }, b{ 6, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	o.begins(Request{ b, 4, 8, { 22 } });
	CHECK(o.node.request() == a);
	o.lose({ 3 });
	const auto says_whole = [&](int x, bool hears = true) {	// (hears: it heard this node just now)
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000000 };
		if (hears)
			d.echo = Stamp{ o.node.evidence().life, o.t };
		d.self.shard = x % o.layout.S;
		d.requests = { RequestSaid{ a, 4 } };
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
	};
	says_whole(2);
	CHECK(o.node.request() == b);
	says_whole(3, false);
	CHECK(o.node.request() == b && o.node.hearsay().gone(3, o.t));
	says_whole(3);
	CHECK(o.node.request() == b && !o.node.hearsay().gone(3, o.t));
	o.lose({ 2 });
	CHECK(o.node.hearsay().gone(2, o.t) && !o.node.hearsay().gone(3, o.t));
	CHECK(o.node.request() == b);
}

// A step's values go into its stage's log as they come to be held, each put to the storage once: what it takes (what the
// stage before hands on), what it comes to have (the head's sum), what it makes (what it hands on to the head); not the
// request nor the token. Once each of step 0's is put the log is put through step 0, written or not; the storage's word
// that one is written leaves it in the log, no more being written. The lane given to another request before this one is over: its log stays,
// and the next run of the request has it again. The request over: its log is dropped. Node 1, on the last stage
TEST(node_logs_a_steps_values)
{
	OneNode o;
	const RequestId a{ 5, 2 }, b{ 6, 1 };
	const LogId log{ a, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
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
	CHECK(o.node.log(log) && o.node.log(log)->putting().size() == 3 && o.node.log_to().shared == 0 && o.node.record().log_to == o.node.log_to());
	for (const Name &n : step0_logged)
		o.node.input(o.t, Stored::log_written(log, n));
	CHECK(o.node.log(log)->has(step0_logged[2]) && o.node.log(log)->putting().empty() && o.node.log_to().shared == 0);
	// another request before a, which is not over: a's log stays, and comes back with a
	o.goes_to(Request{ b, 4, 8, { 22 } });
	CHECK(o.storage.logs_dropped.empty() && o.node.log(log) && o.node.log(log)->has(step0_logged[0]) && o.node.log_to().shared == EMPTY);
	computes(o.said, a);
	o.said.requests.push_back(ended(b));
	o.hears();
	CHECK(o.node.run_no() == 3 && o.node.log_to().shared == 0 && o.storage.logs_dropped.empty() && o.storage.logged.size() == 3);
	// a ended: its log is dropped
	o.said.requests = { ended(a) };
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
	const RequestId a{ 5, 2 }, b{ 6, 1 };
	const LogId log{ a, 1 };
	const Name in = handed_name(a, 0, 0), head = sum_name(a, 1, head_round, 0), next = handed_name(a, 0, 1);
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(in, handed(11, 'a'));
	const Ticket first{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.piece(head, std::vector<char>(4, 's'));
	o.node.input(o.t, Computed::hidden(first, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::done(first, StepResult{ true, 33 }));
	for (const auto &[id, n] : o.storage.logged)
		o.node.input(o.t, Stored::log_written(id, n));
	CHECK(o.storage.logged.size() == 3 && o.storage.log_reads.empty());
	o.goes_to(Request{ b, 4, 8, { 22 } });
	const size_t sent = o.net.sent.size();
	const auto asked_since = [&](const Name &n) {
		for (size_t k = sent; k < o.net.sent.size(); k++)
			for (const Ask &q : o.net.sent[k].second.asks)
				if (q.name == n)
					return true;
		return false;
	};
	computes(o.said, a);
	o.said.requests.push_back(ended(b));
	o.hears();
	CHECK(o.node.record().cache == EMPTY && o.storage.log_reads == (std::vector<std::pair<LogId, Name>>{ { log, in }, { log, head } }));
	CHECK(!asked_since(in) && !asked_since(head) && asked_since(next) && o.compute.jobs.size() == 1);
	o.node.input(o.t, Stored::log_read(log, in, true, handed(11, 'a')));
	CHECK(o.compute.jobs.size() == 2 && o.node.has(in));
	if (o.compute.jobs.size() == 2) {
		const StepJob &j = o.compute.jobs[1];
		CHECK(j.run.no == 3 && j.step == 0 && j.tokens == (std::vector<int32_t>{ 11 }) && j.hidden == std::vector<char>(4, 'a'));
		const Ticket again{ o.compute.epoch, 3, j.kv_cache_version, 0 };
		o.node.input(o.t, Stored::log_read(log, head, true, std::vector<char>(4, 's')));
		o.node.input(o.t, Computed::hidden(again, std::vector<char>(4, 'h')));
		o.node.input(o.t, Computed::done(again, StepResult{ true, 33 }));
	}
	CHECK(o.node.record().cache == 0 && o.node.record().tokens == 1 && o.node.has(token_name(a, 0)) && !o.node.has(head));
	CHECK(o.storage.logged.size() == 3 && o.storage.log_reads.size() == 2 && !asked_since(in) && !asked_since(head));
}

// A node fills its log of its stage's nodes (Lane::fill). Two stages of two shards, two nodes each: node 2, on shard 2
// with the request and its weights not loaded. Node 7, on its stage's other shard, says its log is put through step 9:
// node 2 asks it, and no node of stage 0, for what each of the first five steps takes alike (what stage 0 hands on, the
// sum of its handoff, the head's sum): as many steps as its link down takes links up at once, and no step more. What
// comes is put to its log; while that is not written no step more is asked for, and once it is the next five are,
// through the step node 7 said: node 3 says the same by then, and each value is asked of one of the two, the one that is
// asked for fewer at the time.
// Both say their logs are put through step 6 since (as nodes whose storage was emptied say less): within a poll period
// the steps past it are asked for no more
TEST(node_fills_its_log_of_its_stage)
{
	OneNode o(block_layout(2, 2, 9, 1), 2, Settings{}, true);
	const RequestId a{ 9, 1 };
	const LogId log{ a, 1 };
	const auto takes = [&](int32_t i) { return std::vector<Name>{ handed_name(a, 0, i), sum_name(a, 0, handoff_round, i), sum_name(a, 1, head_round, i) }; };
	o.begins(Request{ a, 12, 8, { 11 } });
	CHECK(o.node.shard() == 2 && o.node.record().prompt && o.node.record().cache == NONE);
	o.weights_come(weights_name(2, 0));
	const auto says = [&](int x, int32_t to = 9) {	// node x, on shard 3: its log is put through step `to`
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		d.self.shard = 3;
		d.self.loaded = true;
		computes(d, a);
		d.section.rec.prompt = true;
		d.section.rec.cache = to;
		d.section.rec.log_to = LogTo{ to, to };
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
	std::map<int, int> of;	// so many of the next five steps' are asked of each
	for (int32_t i = 5; i < 10; i++)
		for (const Name &n : takes(i)) {
			const int x = o.net.asked(7, n) ? 7 : 3;
			of[x]++;
			CHECK(o.net.asked(x, n) && !o.net.asked(10 - x, n), n.str());
		}
	CHECK(of[3] + of[7] == 15 && std::abs(of[3] - of[7]) == 1);
	CHECK(!o.net.asked(7, handed_name(a, 0, 10)) && !o.net.asked(3, handed_name(a, 0, 10)) && o.node.record().cache == NONE);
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

// What it fills its log with waits for its storage with what its other logs have waiting: node 2 goes to another
// request with five steps of the last one's not written, and asks for none of that one's log; for one step of it as
// one of those is written, and for five once they all are
TEST(node_fills_no_more_than_its_storage_takes)
{
	OneNode o(block_layout(2, 2, 9, 1), 2, Settings{}, true);
	o.weights_come(weights_name(2, 0));
	const RequestId a{ 9, 2 }, b{ 10, 1 };
	const auto takes = [&](const RequestId &r, int32_t i) { return std::vector<Name>{ handed_name(r, 0, i), sum_name(r, 0, handoff_round, i), sum_name(r, 1, head_round, i) }; };
	const auto begins = [&](const RequestId &r) {	// node 7, on shard 3, says its log of r is put through step 9
		o.begins(Request{ r, 12, 8, { 11 } });
		Datagram d;
		d.from = 7;
		d.stamp = Stamp{ Life{ 1, 17 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		d.self.shard = 3;
		d.self.loaded = true;
		computes(d, r);
		d.section.rec.prompt = true;
		d.section.rec.cache = 9;
		d.section.rec.log_to = LogTo{ 9, 9 };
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
	begins(a);
	CHECK(asked(a) == 5);
	for (int32_t i = 0; i < 5; i++)
		for (const Name &n : takes(a, i))
			o.piece(n, n.kind == Kind::handed ? handed(11 + i, 'a') : std::vector<char>(4, 's'));
	CHECK(o.node.steps_unwritten() == 5);
	begins(b);
	CHECK(asked(b) == 0, std::format("{} steps", asked(b)));
	written(0);
	CHECK(asked(b) == 1, std::format("{} steps", asked(b)));
	for (int32_t i = 1; i < 5; i++)
		written(i);
	CHECK(asked(b) == 5 && o.node.steps_unwritten() == 0, std::format("{} steps", asked(b)));
}

// What comes by its link down for no step that waits takes five places in all: its shard's weights first, then its log,
// then what is one more copy. Node 2, alone on its shard (node 6 is gone), whose storage holds nothing; its shard's weights
// are four ranges, two of them on their way of the one node that holds them, whose link up takes a place, and it asks for
// four steps of its log: the same four while two ranges have come and its storage has written neither, though it asks for
// one of the two left only. Its weights in its storage, it is to pull the other shard the layout has it hold: it fills five
// steps, and asks for no range of that shard until its log is filled
TEST(node_fills_its_log_with_what_its_weights_leave_of_its_link)
{
	Settings set;
	set.range_kb = 1;
	OneNode o(block_layout(2, 2, 9, 2), 2, set, true, {}, 4 * 1024);
	const RequestId a{ 9, 1 };
	const int other = o.layout.stores[2] == std::set<int>{ 2, 3 } ? 3 : -1;
	CHECK(other == 3);
	o.lose({ 6 });
	const auto takes = [&](int32_t i) { return std::vector<Name>{ handed_name(a, 0, i), sum_name(a, 0, handoff_round, i), sum_name(a, 1, head_round, i) }; };
	o.begins(Request{ a, 12, 8, { 11 } });
	const auto says = [&](int32_t to) {	// node 7, on shard 3 with its weights and shard 2's, says its log is put through step `to`
		Datagram d;
		d.from = 7;
		d.stamp = Stamp{ Life{ 1, 17 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		d.self.shard = 3;
		d.self.loaded = true;
		computes(d, a);
		d.section.rec.prompt = true;
		d.section.rec.cache = to;
		d.section.rec.log_to = LogTo{ to, to };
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
	CHECK(ranges(2) == 2 && steps() == 4, std::format("{} ranges, {} steps", ranges(2), steps()));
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
	CHECK(ranges(2) == 1 && steps() == 4, std::format("{} ranges, {} steps", ranges(2), steps()));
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
	o.begins(Request{ a, 4, 8, { 11 } });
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
			if (to == o.last && d.piece && d.piece->name == out && !d.piece->parity)
				offs.push_back(d.piece->off / piece_bytes);
		std::sort(offs.begin(), offs.end());
		return offs;
	};
	CHECK(!o.node.has(out) && given().empty());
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
	const RequestId a{ 5, 2 }, b{ 6, 1 };
	const LogId log{ a, 1 };
	const Name in = handed_name(a, 0, 0), head = sum_name(a, 1, head_round, 0), out = handed_name(a, 1, 0);
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(in, handed(11, 'a'));
	const Ticket step0{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.piece(head, std::vector<char>(4, 's'));
	o.node.input(o.t, Computed::hidden(step0, std::vector<char>(4, 'h')));
	const auto given = [&](const Name &n) {
		return std::count_if(o.net.sent.begin(), o.net.sent.end(),
				     [&](const auto &s) { return s.first == o.last && s.second.piece && s.second.piece->name == n && !s.second.piece->parity; });
	};
	const auto ask = [&](const Name &n) {
		o.said.asks = { Ask{ n, 0, 0 } };
		o.hears();
		o.said.asks.clear();
	};
	ask(out);
	CHECK(o.node.has(in) && o.node.has(head) && o.node.has(out) && given(out) == 1 && o.storage.log_reads.empty());
	o.node.input(o.t, Computed::done(step0, StepResult{ true, 33 }));
	CHECK(!o.node.has(in) && !o.node.has(head) && !o.node.has(out) && o.node.log(log)->has(out) && o.node.record().log_to.shared == 0);
	for (const auto &[id, n] : o.storage.logged)
		o.node.input(o.t, Stored::log_written(id, n));
	// its lane runs b: a's log stays
	o.goes_to(Request{ b, 4, 8, { 22 } });
	CHECK(!o.node.has(in) && o.node.log(log) && o.node.log(log)->has(in));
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
	// a ends while a value of its log is read: the read finds no log, and that is no fault
	ask(out);
	CHECK(o.storage.log_reads.size() == 4 && o.storage.log_reads.back().second == out);
	o.said.requests = { ended(a) };
	o.hears();
	CHECK(!o.node.log(log));
	o.node.input(o.t, Stored::log_read(log, out, false, {}));
	CHECK(o.storage.restarts == 1);
}

// A value of its logs asked for whatever becomes of the request here. What stage 0 hands on is in the logs of two stages, for the
// node took it on stage 1 and made it on stage 0 since: it is read of one of them, once, and given to each that asked.
// One its storage has not written yet is asked of it all the same. The request over while a value is read: who waits for
// it is told at once that it is not to come, and what is read is given to no one and goes. The storage could not read one:
// it is not read of the other stage's log, for the storage is emptied whole
TEST(node_gives_of_its_logs_whatever_becomes_of_the_request)
{
	const RequestId a{ 5, 2 }, b{ 6, 1 };
	const Name in = handed_name(a, 0, 0), head = sum_name(a, 1, head_round, 0);
	const auto given = [](const OneNode &o, int to, const Name &n) {
		return std::count_if(o.net.sent.begin(), o.net.sent.end(), [&](const auto &s) { return s.first == to && s.second.piece && s.second.piece->name == n && !s.second.piece->parity; });
	};
	const auto asks = [](OneNode &o, int x, const Name &n) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000000 };
		d.self.shard = x % 2;
		d.asks = { Ask{ n, 0, 0 } };
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
	};
	for (const bool ok : { true, false }) {
		OneNode o(block_layout(2, 1, 5, 1), 1, {}, false, { StoredLog{ LogId{ a, 0 }, { in } }, StoredLog{ LogId{ a, 1 }, { in, head } } });
		CHECK(o.node.request() == a && o.node.run_no() == 1);
		asks(o, 0, in);
		asks(o, 2, in);
		CHECK(o.storage.header_reads == std::vector<Name>{ request_name(a) });	// (it goes on with it, told of it by its storage alone)
		CHECK(o.storage.log_reads == (std::vector<std::pair<LogId, Name>>{ { LogId{ a, 0 }, in } }));
		o.node.input(o.t, Stored::log_read(LogId{ a, 0 }, in, ok, ok ? handed(11, 'a') : std::vector<char>{}));
		CHECK(given(o, 0, in) == ok && given(o, 2, in) == ok && o.storage.log_reads.size() == 1 && o.storage.restarts == !ok);
	}
	// not written yet, and its lane runs b
	OneNode o;
	const LogId log{ a, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(in, handed(11, 'a'));
	o.begins(Request{ b, 4, 8, { 22 } });
	CHECK(!o.node.has(in) && o.node.log(log) && o.node.log(log)->puts(in));
	asks(o, 0, in);
	CHECK(o.storage.log_reads == (std::vector<std::pair<LogId, Name>>{ { log, in } }));
	// a ended meanwhile
	o.net.sent.clear();
	o.said.requests = { ended(a) };
	o.hears();
	CHECK(!o.node.log(log) && std::any_of(o.net.sent.begin(), o.net.sent.end(), [](const auto &s) { return s.first == 0; }));
	o.node.input(o.t, Stored::log_read(log, in, true, handed(11, 'a')));
	CHECK(given(o, 0, in) == 0 && o.storage.restarts == 0);
	const uint64_t held = o.node.held_bytes();
	o.node.input(o.t += ms_ns(2 * o.set.tick_ms), Due{});
	CHECK(o.node.held_bytes() < held);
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
	o.begins(Request{ a, 4, 8, { 11 } });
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
	const RequestId a{ 5, 2 }, b{ 6, 1 };
	const LogId log{ a, 1 };
	const Name in = handed_name(a, 0, 0), head = sum_name(a, 1, head_round, 0), out = handed_name(a, 1, 0);
	const Name later = handed_name(a, 1, 5), other = handed_name(RequestId{ 7, 1 }, 1, 0);
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(in, handed(11, 'a'));
	const Ticket step0{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.piece(head, std::vector<char>(4, 's'));
	o.node.input(o.t, Computed::hidden(step0, std::vector<char>(4, 'h')));
	// what the node answers the last node of the values it asks for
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
			if (to == o.last)
				said.insert(said.end(), d.answers.begin(), d.answers.end());
		return said;
	};
	CHECK(answers({ out, later, other }) == (std::vector<Answer>{ Answer{ out, true, 0 }, Answer{ later, false, 0, false, true }, Answer{ other } }));
	CHECK(answers({}).empty());
	// the step done, its lane runs b: a's values are let go of in memory, its log stays
	o.node.input(o.t, Computed::done(step0, StepResult{ true, 33 }));
	for (const auto &[id, n] : o.storage.logged)
		o.node.input(o.t, Stored::log_written(id, n));
	o.goes_to(Request{ b, 4, 8, { 22 } });
	CHECK(!o.node.has(in) && o.node.log(log) && o.node.log(log)->has(in));
	CHECK(answers({ in }) == (std::vector<Answer>{ Answer{ in, true, 0, true } }) && o.storage.log_reads.size() == 1);
	o.node.input(o.t, Stored::log_read(log, in, true, handed(11, 'a')));
	CHECK(answers({ in, other }) == (std::vector<Answer>{ Answer{ in, true, 0 }, Answer{ other } }));
}

// However many nodes ask at once for what its log holds, a node reads three values at a time, the first asked first, and the
// askers hear that it reads: what it holds in memory for others does not grow with them. Three nodes ask for the same
// three values and one for a fourth; each value is read once, and given to every node that asked for it
TEST(node_reads_a_few_of_its_logs_at_once)
{
	OneNode o(block_layout(2, 1, 9, 1), 1);
	const RequestId a{ 9, 2 }, b{ 10, 1 };
	const LogId log{ a, 1 };
	std::vector<Name> held;
	for (int32_t i = 0; i < 4; i++)
		held.push_back(handed_name(a, 0, i));
	o.begins(Request{ a, 8, 8, { 11 } });
	for (int32_t i = 0; i < 4; i++) {
		o.piece(held[(size_t)i], handed(i == 0 ? 11 : 32 + i, 'a'));	// (of the token the step before gave)
		CHECK(o.compute.jobs.size() == (size_t)i + 1);
		const Ticket step{ o.compute.epoch, 1, o.compute.jobs.back().kv_cache_version, i };
		o.piece(sum_name(a, 1, head_round, i), std::vector<char>(4, 's'));
		o.node.input(o.t, Computed::hidden(step, std::vector<char>(4, 'h')));
		o.node.input(o.t, Computed::done(step, StepResult{ true, 33 + i }));
		o.writes();
	}
	o.goes_to(Request{ b, 4, 8, { 22 } });
	for (const Name &n : held)
		CHECK(!o.node.has(n) && o.node.log(log)->has(n));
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
	CHECK(were_read() == (std::vector<Name>{ held[2], held[0], held[1] }));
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
	computes(o.said, a);
	const auto says = [&](int32_t x, const std::vector<Answer> &answers) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 3 }, o.t += 1000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 500 };
		d.self.shard = x % 2;
		d.self.loaded = true;
		computes(d, a);
		d.section.rec.prompt = true;
		if (x % 2 == 0) {
			d.section.rec.cache = 0;
			d.section.rec.log_to = LogTo{ 0, EMPTY };
		}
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
	o.begins(Request{ a, 3, 2, { 11, 12, 13, 14 } });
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
		p.begins(Request{ a, n_gen, 2, { 11 } });
		CHECK(p.compute.jobs.size() == 1);
		if (p.compute.jobs.size() == 1)
			CHECK(p.compute.jobs[0].T == 1 && p.compute.jobs[0].again == (n_gen == 2) && p.compute.jobs[0].next.empty());
	}
}

// A step begins once what it takes is there, however far the others are: node 0, on stage 0, computes the chunks of a
// prompt one after another, none of the others' made; its storage keeps up. Of
// the steps done its memory holds nothing
TEST(node_begins_a_step_however_far_the_others_are)
{
	OneNode o(block_layout(2, 1, 5, 1), 0);
	const RequestId a{ 5, 1 };
	o.begins(Request{ a, 3, 2, std::vector<int32_t>(12, 11) });
	for (int32_t i = 0; i < 6; i++) {
		CHECK(o.compute.jobs.size() == (size_t)i + 1 && o.compute.jobs.back().step == i);
		if (o.compute.jobs.size() != (size_t)i + 1)
			return;
		const uint32_t version = o.compute.jobs.back().kv_cache_version;
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, i }, std::vector<char>(4, 'h')));
		CHECK(o.node.has(handed_name(a, 0, i)));
		o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, i }, StepResult{}));
		CHECK(!o.node.has(handed_name(a, 0, i)) && o.node.record().cache == i && o.node.record().log_to.shared == i);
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
	o.begins(Request{ a, 3, 2, std::vector<int32_t>(12, 11) });
	const auto computes = [&](int32_t i) {
		CHECK(o.compute.jobs.back().step == i);
		const uint32_t version = o.compute.jobs.back().kv_cache_version;
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, i }, std::vector<char>(4, 'h')));
		o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, i }, StepResult{}));
	};
	const uint64_t before = o.node.held_bytes();
	computes(0);
	CHECK(o.compute.jobs.size() == 2 && !o.node.held_back() && o.node.steps_unwritten() == 1);
	computes(1);
	CHECK(o.compute.jobs.size() == 2 && o.node.held_back() && o.node.record().cache == 1 && o.node.steps_unwritten() == 2);
	CHECK(!o.node.has(handed_name(a, 0, 0)) && o.node.held_bytes() >= before + 2 * 12);
	for (int k = 0; k < 3; k++)
		o.hears();
	CHECK(o.compute.jobs.size() == 2 && o.node.counts().steps_held_back == 1);	// a step held back, however often looked at
	o.node.input(o.t, Stored::log_written(o.storage.logged[0].first, o.storage.logged[0].second));
	o.written = 1;
	o.hears();
	CHECK(o.compute.jobs.size() == 3 && !o.node.held_back() && o.node.steps_unwritten() == 1);
	computes(2);
	CHECK(o.node.held_back() && o.node.counts().steps_held_back == 2);
	o.writes();
	o.hears();
	CHECK(o.compute.jobs.size() == 4 && o.node.steps_unwritten() == 0);
}

// Its next request waits for what the last one left its storage to write, as for steps of its own. A storage that writes
// nothing: a's two steps wait to be written, and its third does not begin; nor does the first of the next request, until
// they are
TEST(node_held_back_by_what_the_last_request_left)
{
	OneNode o(block_layout(2, 1, 5, 1), 0);
	const RequestId a{ 5, 2 }, b{ 6, 1 };
	const auto begins = [&](const RequestId &r) {
		o.begins(Request{ r, 3, 2, std::vector<int32_t>(12, 11) });
	};
	const auto computes = [&](int32_t i) {
		const StepJob &j = o.compute.jobs.back();
		CHECK(j.run.no == 1 && j.step == i);
		const uint32_t version = j.kv_cache_version;
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, i }, std::vector<char>(4, 'h')));
		o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, i }, StepResult{}));
	};
	begins(a);
	computes(0);
	CHECK(o.node.steps_unwritten() == 1 && o.compute.jobs.size() == 2 && !o.node.held_back());
	computes(1);
	CHECK(o.compute.jobs.size() == 2 && o.node.held_back());
	o.goes_to(Request{ b, 3, 2, std::vector<int32_t>(12, 11) });
	CHECK(o.compute.jobs.size() == 2 && o.node.held_back() && o.node.run_no() == 2);
	o.writes();
	o.hears();
	CHECK(o.compute.jobs.size() == 3 && o.compute.jobs.back().run.no == 2 && o.compute.jobs.back().step == 0 && !o.node.held_back());
}

// A node goes to a shard with no node on it once a node of its own with a lower id said that it is on it, and not before:
// it asks it, and then goes at once, its KV cache let go of in the midst of a step. Two stages of one shard: node 2 on
// shard 0 with node 0
TEST(node_goes_to_a_shard_with_no_node)
{
	OneNode o(block_layout(2, 1, 5, 1), 2);
	const RequestId a{ 5, 1 };
	o.begins(Request{ a, 3, 2, { 11, 12, 13, 14 } });
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, 0 }, StepResult{}));
	CHECK(o.node.record().cache == 0 && o.compute.jobs.size() == 2);
	// nodes 1 and 3 gone, shard 1 has none. Node 0 said nothing: the node stays, its KV cache and its step with it, and
	// asks node 0 about itself each meeting period
	o.lose({ 1, 3 });
	CHECK(o.node.shard() == 0 && o.compute.dropped.empty() && o.node.record().cache == 0 && o.node.counts().moves == 0);
	o.net.sent.clear();
	o.meets();
	CHECK(o.node.shard() == 0 && std::any_of(o.net.sent.begin(), o.net.sent.end(), [](const auto &s) { return s.first == 0 && s.second.asking && !s.second.meeting; }));
	// node 0 answers that it is on shard 0: the node goes, in the midst of step 1
	o.answers(0, 0);
	o.meets();
	CHECK(o.node.shard() == 1 && o.node.spared_by() == 0 && o.compute.dropped == (std::vector<uint32_t>{ 1 }) && o.node.record().cache == NONE && o.node.counts().moves == 1);
}

// A node's record says the step it computes, at the head too, and once the step is made, its KV cache; what it has made
// of the step meanwhile it holds, and gives as it is asked. Two stages of two shards; node 2 on shard 2, the last
// stage's partner of stage 0's shards 0 and 1
TEST(node_record_at_the_head)
{
	OneNode o(block_layout(2, 2, 9, 1), 2);
	const RequestId a{ 9, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1 && o.node.record().step == 0 && !o.node.has(handed_name(a, 1, 0)));
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	// what its stage hands on, the head's input, made: it holds it, and nothing of the head's all-reduce yet
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	CHECK(o.node.record().step == 0 && o.node.has(handed_name(a, 1, 0)));
	// its best of the head's rows: its part of the head's all-reduce is that and the bests of the shards before it whose
	// partner it is, which it asks for
	o.node.input(o.t, Computed::partial({ o.compute.epoch, 1, version, 0 }, head_round, std::vector<char>(8, 'm'), 8));
	CHECK(!o.node.has(part_name(a, 2, head_round, 0)));
	o.piece(part_name(a, 0, head_round, 0), std::vector<char>(8, 'x'));
	CHECK(!o.node.has(part_name(a, 2, head_round, 0)));
	o.piece(part_name(a, 1, head_round, 0), std::vector<char>(8, 'y'));
	CHECK(o.node.record().step == 0 && o.node.record().cache == EMPTY && o.node.has(part_name(a, 2, head_round, 0)));
	// the step done: of a step made, the record says its KV cache
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, 0 }, StepResult{ true, 33 }));
	CHECK(o.node.record().cache == 0 && o.node.record().step == NONE);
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
	CHECK(o.node.shard() == 0 && o.node.counts().moves == 0);	// (what node 0 said before it was matched is no word to leave on)
	o.answers(0, 0);
	CHECK(o.node.shard() == 1 && !o.node.shard_loaded());
	o.begins(Request{ a, 4, 8, { 11 } });
	CHECK(o.node.run_no() == 1);
	o.node.input(o.t, Computed::head({ o.compute.epoch, 1, 0, 0 }, std::vector<char>(8, 'm')));
	CHECK(o.node.has(part_name(a, 0, head_round, 0)) && !o.node.has(part_name(a, 1, head_round, 0)));
}

// The head's part a node makes for others is the run's work, of no KV cache: asked of its compute side once, it is made
// and answered though the node's KV cache is lost meanwhile, and is not asked a second time. It is
// of the weights loaded when it was asked: after another load, which answers nothing asked before it, it is asked anew
TEST(node_heads_part_outlives_its_kv_cache)
{
	OneNode o(block_layout(2, 2, 9, 1), 4);
	const RequestId a{ 9, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	// asked for its shard's part of the head's of step 0: once it has the head's input, its compute side is asked
	o.said.asks = { Ask{ part_name(a, 0, head_round, 0), 0, 65536 } };
	o.hears();
	o.said.asks.clear();
	o.piece(handed_name(a, 1, 0), handed(11, 'h'));
	CHECK(o.compute.heads == (std::vector<int32_t>{ 0 }));
	// its KV cache is lost, the head's rows asked are not, and their answer is taken
	o.node.input(o.t, Computed::kv_cache_lost({ o.compute.epoch, 1, o.compute.jobs.back().kv_cache_version, 0 }));
	CHECK(o.compute.dropped == (std::vector<uint32_t>{ 1 }) && o.compute.forgotten.empty() && o.compute.heads.size() == 1);
	o.node.input(o.t, Computed::head({ o.compute.epoch, 1, 0, 0 }, std::vector<char>(8, 'm')));
	CHECK(o.node.has(part_name(a, 0, head_round, 0)) && o.compute.heads.size() == 1);
	// step 1's asked, then the node goes to shard 1, whose weights it pulls and loads: what was asked is answered no more,
	// and what the part was to be made of goes with it. Asked for shard 1's part of that step, the node takes it again and
	// asks its compute side
	o.said.asks = { Ask{ part_name(a, 0, head_round, 1), 0, 65536 } };
	o.hears();
	o.said.asks.clear();
	o.piece(handed_name(a, 1, 1), handed(12, 'h'));
	CHECK(o.compute.heads == (std::vector<int32_t>{ 0, 1 }));
	o.answers(0, 0);
	o.lose({ 1, 5, 6, 7 });
	CHECK(o.node.shard() == 0 && o.node.counts().moves == 0);	// (what node 0 said before it was matched is no word to leave on)
	o.answers(0, 0);
	o.piece(weights_name(1, 0), std::vector<char>(1, 'w'));
	o.node.input(o.t, Stored::range_written(weights_name(1, 0)));
	CHECK(o.compute.epoch == 2);
	o.node.input(o.t, Computed::loaded(o.compute.epoch, true));
	CHECK(o.node.shard() == 1 && o.node.shard_loaded() && o.compute.heads.size() == 2 && !o.node.has(handed_name(a, 1, 1)));
	o.said.asks = { Ask{ part_name(a, 1, head_round, 1), 0, 65536 } };
	o.hears();
	o.said.asks.clear();
	o.piece(handed_name(a, 1, 1), handed(12, 'h'));
	CHECK(o.compute.heads == (std::vector<int32_t>{ 0, 1, 1 }));
	o.node.input(o.t, Computed::head({ o.compute.epoch, 1, 0, 1 }, std::vector<char>(8, 'n')));
	CHECK(o.node.has(part_name(a, 1, head_round, 1)));
}

// The head's part of a step, asked by a node of the last stage that computes that step again: what the part is made of,
// what the last stage handed on of the step, is held until the part is made, though no step of its own takes it; then
// it goes. Node 4, of shard 0, with no step of its own begun: a request of 16 steps, the part asked of step 5
TEST(node_makes_a_heads_part_of_a_step_long_past)
{
	OneNode o(block_layout(2, 2, 9, 1), 4);
	const RequestId a{ 9, 1 };
	o.begins(Request{ a, 16, 8, { 11 } });
	const Name part = part_name(a, 0, head_round, 5), of = handed_name(a, 1, 5);
	o.said.asks = { Ask{ part, 0, 65536 } };
	o.hears();
	o.said.asks.clear();
	CHECK(o.compute.heads.empty());
	o.piece(of, handed(12, 'h'));
	CHECK(o.unused() == 0 && o.compute.heads == (std::vector<int32_t>{ 5 }), std::format("{} pieces unused, {} heads asked", o.unused(), o.compute.heads.size()));
	CHECK(o.node.has(of));
	o.node.input(o.t, Computed::head({ o.compute.epoch, 1, 0, 5 }, std::vector<char>(8, 'm')));
	CHECK(o.node.has(part) && !o.node.has(of));
}

// What the head's part is made of is asked of the node that asked for the part, each time while it answers: it makes that
// value, if not yet. Another asks for the part: it is asked of that one from then on. That one answers no more: it is
// looked for by name. Node 4, on the first of two stages, asks not kept; nodes 3 and 5 are on the last
TEST(node_takes_what_a_heads_part_is_made_of_from_who_asked_last)
{
	OneNode o(block_layout(2, 1, 9, 1), 4, with(&Settings::asks_kept, 0));
	const RequestId a{ 9, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	const Name part = part_name(a, 0, head_round, 0), of = handed_name(a, 1, 0);
	// node x says that it computes the request too, and may ask for the part; then of whom the node asks `of` till it would
	// ask again
	std::multiset<int> asked;
	const auto says = [&](int x, bool asks) {
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t };
		d.self.shard = 1;
		d.self.loaded = true;
		computes(d, a);
		d.section.rec.prompt = true;
		d.section.rec.cache = EMPTY;
		if (asks)
			d.asks = { Ask{ part, 0, 0 } };
		d.asking = asks;
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
	};
	const auto goes_on = [&] {
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &q : d.asks)
				if (q.name == of)
					asked.insert(to);
		o.net.sent.clear();
	};
	o.net.sent.clear();
	for (int k = 0; k < 12; k++) {
		says(3, true);
		goes_on();
	}
	CHECK(asked.size() >= 10 && asked.count(3) == asked.size(), std::format("asked {} times, of node 3 {}", asked.size(), asked.count(3)));
	asked.clear();
	for (int k = 0; k < 12; k++) {
		says(3, false);
		says(5, true);
		goes_on();
	}
	CHECK(asked.size() >= 10 && asked.count(5) == asked.size(), std::format("asked {} times, of node 5 {}", asked.size(), asked.count(5)));
	asked.clear();
	for (int k = 0; k < 12; k++) {
		says(3, false);
		goes_on();
	}
	CHECK(asked.count(5) >= 1 && asked.count(5) < asked.size() / 2, std::format("asked {} times, of node 5 {}", asked.size(), asked.count(5)));
}

// The tokens of which a step's rows are made are looked for by name, though the node that asked for the rows answers: it
// makes no token by asking, and may lack them as well
TEST(node_looks_for_the_tokens_of_rows_by_name)
{
	OneNode o(block_layout(2, 1, 9, 1), 4, with(&Settings::asks_kept, 0));
	const RequestId a{ 9, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	std::set<int> asked;
	for (int k = 0; k < 12; k++) {
		Datagram d;
		d.from = 3;
		d.stamp = Stamp{ Life{ 1, 13 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t };
		d.self.shard = 1;
		d.self.loaded = true;
		computes(d, a);
		d.section.rec.prompt = true;
		d.section.rec.cache = EMPTY;
		d.asks = { Ask{ rows_name(a, 0, 1), 0, 0 } };
		d.asking = true;
		o.node.input(o.t, Arrived{ 3, encode(d, o.node.group) });
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	}
	for (const auto &[to, d] : o.net.sent)
		for (const Ask &q : d.asks)
			if (q.name == token_name(a, 0))
				asked.insert(to);
	CHECK(asked.size() >= 3, std::format("asked of {}", asked.size()));
}

// A node taken as gone is asked for no value by name, though it is time to ask of it: the others are, each in its turn. It
// is asked about itself all the while, and once it answers it has its turn again. Node 3 asks for what stage 0 hands on: any other node may
// have it, of the stage that makes it or of its own, which takes it
TEST(node_asks_no_node_that_is_gone_by_name)
{
	OneNode o(block_layout(2, 1, 9, 1), 3, with(&Settings::asks_kept, 0));
	const RequestId a{ 9, 1 };
	for (int x : { 0, 1, 2, 4, 5, 6, 7 })
		o.answers(x, x % 2);
	o.lose({ 2 });
	o.begins(Request{ a, 4, 8, { 11 } });
	const Name n = handed_name(a, 0, 0);
	bool about_itself = false;
	// for so long: of whom it asked for the value. All it speaks to answer, node 2 only if it is back
	const auto asked_in = [&](uint64_t span, bool back) {
		std::set<int> of;
		for (const uint64_t until = o.t + span; o.t < until;) {
			o.net.sent.clear();
			o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
			std::set<int> to;
			for (const auto &[x, d] : o.net.sent) {
				to.insert(x);
				for (const Ask &q : d.asks)
					if (q.name == n)
						of.insert(x);
			}
			about_itself |= o.net.asked_about_itself(2);
			for (int x : to)
				if (x == o.last) {
					o.said.echo = o.net.last.at(x);
					o.hears();
				} else if (x != 2 || back)
					o.answers(x, x % 2);
		}
		return of;
	};
	CHECK(o.node.hearsay().gone(2, o.t));
	CHECK(asked_in(2 * o.node.times.timeout, false) == (std::set<int>{ 0, 1, 4, 5, 6, 7, 8 }) && o.node.hearsay().gone(2, o.t));
	CHECK(about_itself);
	CHECK(asked_in(2 * o.node.times.timeout, true) == (std::set<int>{ 0, 1, 2, 4, 5, 6, 7, 8 }) && !o.node.hearsay().gone(2, o.t));
}

// A storage emptied: the node pulls its shard's weights again and loads them, then pulls the tables the layout has it
// hold. Until they are there it says it has none, and a step's rows are another node's to give; from then it says it
// has them, and reads its rows of its own storage as it would for a node that asked, though its weights were loaded
// with no tables there
TEST(node_pulls_its_tables_again)
{
	OneNode o(block_layout(2, 1, 5, 1), 0, {}, true);	// node 0, of stage 0, which reads tables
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
	o.begins(Request{ a, 4, 8, { 11 } });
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
	CHECK(o.node.record().cache == 0 && o.node.record().log_to.shared == 0 && !o.node.log(LogId{ a, 0 })->has(rows_name(a, 0, 0)));
}

// ... and the tables come while a step is computed. The rows of the step after it, asked of another node ahead of that
// step, are asked no more from then: what the node wants follows from what its storage holds, as it is, and the rows
// are read of its own storage as that step begins
TEST(node_asks_no_rows_once_its_tables_came)
{
	OneNode o(block_layout(2, 1, 5, 1), 0, {}, true);	// node 0, of stage 0, which reads tables
	const auto asked = [&](const Name &n) {
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &a : d.asks)
				if (a.name == n)
					return true;
		return false;
	};
	o.hears();
	o.piece(weights_name(0, 0), std::vector<char>(1, 'w'));
	o.node.input(o.t, Stored::range_written(weights_name(0, 0)));
	o.node.input(o.t, Computed::loaded(o.compute.epoch, true));
	// a request of several steps: its first step's rows come of another node, and the step is computed
	const RequestId a{ 9, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(rows_name(a, 0, 0), std::vector<char>(6, 'r'));
	CHECK(o.compute.jobs.size() == 1 && o.storage.rows.empty());
	// meanwhile the next step's rows are asked of another node, ahead of the step
	o.net.sent.clear();
	o.t += 200000000;
	o.hears();
	CHECK(asked(rows_name(a, 0, 1)));
	// the tables come, the step still computed: the next step's rows are asked of no one from then
	o.piece(tables_name(0, 0), std::vector<char>(1, 't'));
	o.node.input(o.t, Stored::range_written(tables_name(0, 0)));
	CHECK(o.storage.held == (std::vector<Name>{ weights_name(0, 0), tables_name(0, 0) }) && o.compute.jobs.size() == 1);
	o.net.sent.clear();
	o.t += 200000000;
	o.hears();
	CHECK(!asked(rows_name(a, 0, 1)) && o.storage.rows.empty());
}

// What its storage is to hold and does not a node pulls. Two stages of a shard, each reading tables, five nodes; node 4's
// storage is to hold both stages' tables, the others' their own stage's. Emptied, it pulls its shard's weights and the
// other shard's, then stage 0's tables, and stage 1's
TEST(node_fills_its_storage)
{
	Layout layout = block_layout(2, 1, 5, 1);
	layout.stores[4].insert(1);	// (a block's storages are alike: node 4's alone is to hold the other stage's shard besides)
	layout.storers[1].push_back(4);
	layout.table_stages = { 0, 1 };
	OneNode o(layout, 4, {}, true);
	auto says = [&](int from, std::optional<Piece> piece = std::nullopt) {
		Datagram d;
		d.from = from;
		d.stamp = Stamp{ Life{ 1, (uint32_t)from + 1 }, o.t };
		if (auto it = o.net.last.find(from); it != o.net.last.end())
			d.echo = it->second;
		d.self.shard = from % o.layout.S;
		d.self.loaded = true;
		d.roster = o.node.roster().digest();	// (its roster the same as the node's: nothing goes back for it)
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
		if (piece)
			o.node.input(o.t, Arrived{ from, encode_piece(*piece, from, o.node.group) });
	};
	auto tick = [&] {	// ... then the answer of every node
		o.node.input(o.t += o.node.tick_ns(), Due{});
		for (int x = 0; x < 4; x++)
			if (o.net.last.count(x))
				says(x);
	};
	const auto asked = [&](const Name &n) {
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &a : d.asks)
				if (a.name == n)
					return true;
		return false;
	};
	const auto comes = [&](const Name &n, int from) {
		says(from, piece_at(n, std::vector<char>(1, 'w'), 0));
		o.node.input(o.t, Stored::range_written(n));
	};
	tick();
	CHECK(asked(weights_name(0, 0)) && !asked(tables_name(0, 0)));
	comes(weights_name(0, 0), 0);
	o.node.input(o.t, Computed::loaded(o.compute.epoch, true));
	tick();
	CHECK(o.node.shard_loaded() && asked(weights_name(1, 0)) && !asked(tables_name(0, 0)));
	comes(weights_name(1, 0), 1);
	tick();
	CHECK(asked(tables_name(0, 0)) && !asked(tables_name(1, 0)) && o.storage.held == (std::vector<Name>{ weights_name(0, 0), weights_name(1, 0) }));
	comes(tables_name(0, 0), 0);
	const auto holds = [&](int g) { return o.layout.holds_tables(4, o.node.self().storage, g); };
	CHECK(o.layout.stored(4, o.node.self().storage) == (std::set<int>{ 0, 1 }) && holds(0) && !holds(1));
	tick();
	CHECK(asked(tables_name(1, 0)));
	comes(tables_name(1, 0), 1);
	tick();
	CHECK(o.storage.held == (std::vector<Name>{ weights_name(0, 0), weights_name(1, 0), tables_name(0, 0), tables_name(1, 0) }));
	CHECK(holds(0) && holds(1));
}

namespace {

// Three stages of a shard each, each reading tables, seven nodes, a block of all three: node 2's storage holds its
// shard's weights, of four ranges, and every stage's tables (and pulls the other shards'). Nodes 0 and 5 ask it, on shards 0 and 2 as
// they say: what node 0 asks of shard 2's weights or of any tables is only one more copy, what node 5 asks of shard 2's
// weights its steps need
struct AskedNode {
	static Layout reading_tables()
	{
		Layout l = block_layout(3, 1, 7, 3);
		l.table_stages = { 0, 1, 2 };
		return l;
	}
	OneNode o{ reading_tables(), 2, {}, false, {}, 4 * Terms{}.range_bytes };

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

// A range of what its storage holds, or a step's rows, not read: the storage is emptied and the process starts again
TEST(node_starts_over_when_its_storage_reads_nothing)
{
	AskedNode a;
	CHECK(a.believes_both());
	const Name w = weights_name(2, 0);
	a.says(0, { a.asks(w) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ w }) && a.o.storage.restarts == 0);
	a.o.node.input(a.o.t, Stored::range_read(w, false, {}));
	CHECK(a.o.storage.restarts == 1);
	OneNode rows(block_layout(2, 1, 5, 1), 0);
	rows.node.input(rows.t, Stored::rows_read(rows.node.run_no() + 1, 0, 0, false, {}));	// (of a run over by now)
	CHECK(rows.storage.restarts == 1);
}

// ... and reads as many ranges at once for them as if it read none for one more copy, which has a room of its own: node 0
// asks for three stages' tables, which are read, and for a range of shard 2's weights, which waits for that room; then node
// 5 for all of shard 2's weights, three ranges read at once. The fourth is read once one of them is given and what may be
// lost of it asked for again, whichever node asks on for one more copy of it
TEST(node_reads_a_shard_for_those_on_it_first)
{
	AskedNode a;
	CHECK(a.believes_both());
	const Name t = tables_name(0, 0), u = tables_name(1, 0), v = tables_name(2, 0);
	a.says(0, { a.asks(t), a.asks(u), a.asks(v), a.asks(a.range(3)) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ t, u, v }));
	const auto five = [&] {
		std::vector<Ask> all;
		for (int32_t r = 0; r < 4; r++)
			all.push_back(a.asks(a.range(r), Class::bulk));
		a.says(5, all);
	};
	five();
	CHECK(a.o.storage.reads == (std::vector<Name>{ t, u, v, a.range(0), a.range(1), a.range(2) }), std::format("{} reads", a.o.storage.reads.size()));
	a.says(0, { a.asks(a.range(0)) });
	CHECK(a.o.storage.reads.size() == 6);
	a.read(a.range(0));
	a.o.node.input(a.o.t += ms_ns(2 * a.o.set.ask_again_ms), Due{});
	CHECK(a.o.storage.reads.size() == 6);
	five();
	a.o.node.input(a.o.t += ms_ns(2 * a.o.set.ask_again_ms), Due{});
	a.o.node.input(a.o.t += ms_ns(2 * a.o.set.tick_ms), Due{});
	CHECK(a.o.storage.reads == (std::vector<Name>{ t, u, v, a.range(0), a.range(1), a.range(2), a.range(3) }), std::format("{} reads", a.o.storage.reads.size()));
}

// ... and what waited to be read as one more copy is read at once when one on that shard asks for it too: node 0 asks
// for three stages' tables (read, as many as are at a time as one more copy), then for shard 2's weights as well (waiting
// behind them); node 5 asks for them
TEST(node_reads_at_once_what_those_on_its_shard_ask_for_as_well)
{
	AskedNode a;
	CHECK(a.believes_both());
	const Name w = weights_name(2, 0), t = tables_name(0, 0), u = tables_name(1, 0), v = tables_name(2, 0);
	a.says(0, { a.asks(t), a.asks(u), a.asks(v) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ t, u, v }));
	a.says(0, { a.asks(t), a.asks(u), a.asks(v), a.asks(w) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ t, u, v }));
	a.says(5, { a.asks(w, Class::bulk) });
	CHECK(a.o.storage.reads == (std::vector<Name>{ t, u, v, w }));
}

// A datagram that names what is none of the layout's values is none of the group's: not heard, whatever else it says
TEST(node_hears_no_name_out_of_the_layout)
{
	OneNode o(block_layout(2, 2, 9, 1), 0);
	const RequestId a{ 9, 1 };
	computes(o.said, a);
	const uint64_t before = o.node.counts().datagrams_in;
	const auto heard_of = [&] { return o.node.requests().ended({ a.requester, 0 }); };
	for (const Name &n : { slice_name(sum_name(a, 0, 0, 0), 2), rows_name(a, 0, -7), part_name(a, 4, head_round, 0) }) {
		o.said.asks = { Ask{ n, 0, 0 } };
		o.hears();
		CHECK(o.node.counts().datagrams_in == before && !heard_of());
	}
	o.said.asks.clear();
	o.node.input(o.t, Arrived{ o.last, encode_piece(piece_at(slice_name(sum_name(a, 0, 0, 0), 2), std::vector<char>(8, 'x'), 0), o.last, o.node.group) });
	CHECK(o.node.counts().datagrams_in == before && o.node.counts().pieces_in == 0 && !heard_of());
	// nor one that says a shard past the layout's four: of the shard its sender is on, of those its storage holds besides,
	// of an entry of the roster (the shard its node is on, those it holds besides, those it left)
	const auto says = [&](const std::function<void(Datagram &)> &what) {
		const Said as_it_was = o.said;
		what(o.said);
		o.hears();
		o.said = as_it_was;
		return o.node.counts().datagrams_in != before || heard_of();
	};
	const auto entry = [](int32_t shard, int32_t besides, std::vector<int32_t> left) {
		Listing e{ 5, Life{ 1, 7 }, 1, shard, {}, std::move(left) };
		if (besides >= 0)
			e.storage.hold_besides(besides);
		return e;
	};
	CHECK(!says([](Datagram &d) { d.self.shard = 4; }) && !says([](Datagram &d) { d.self.storage.hold_besides(4); }));
	CHECK(!says([](Datagram &d) { d.self.storage.more = { 1, 0 }; }));	// (a byte past the layout's)
	CHECK(!says([&](Datagram &d) { d.entries = { entry(4, -1, {}) }; }) && !says([&](Datagram &d) { d.entries = { entry(1, 4, {}) }; }) &&
	      !says([&](Datagram &d) { d.entries = { entry(1, -1, { 0, 4 }) }; }));
	CHECK(says([&](Datagram &d) { d.entries = { entry(1, 3, { 0, 3 }) }; }) && heard_of());
}

// A sum of a node that holds it, and a part that is to be made soon. Two stages of two shards again: node 2 at the head's
// all-reduce lacks the part of shard 3, of nodes 3 (its counterpart) and 7. Node 3 answers, at the step, its part not
// made: the part is asked of it, and the sum of no one. Node 7 says its step is made, so it holds the sum: the sum is
// asked of node 7 at once
TEST(node_takes_a_sum_at_once_of_a_node_that_holds_it)
{
	OneNode o(block_layout(2, 2, 9, 1), 2);
	const RequestId a{ 9, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::partial({ o.compute.epoch, 1, version, 0 }, head_round, std::vector<char>(8, 'm'), 8));
	o.piece(part_name(a, 0, head_round, 0), std::vector<char>(8, 'x'));
	o.piece(part_name(a, 1, head_round, 0), std::vector<char>(8, 'y'));
	CHECK(o.node.has(part_name(a, 2, head_round, 0)));
	const Name part = part_name(a, 3, head_round, 0), sum = sum_name(a, 1, head_round, 0);
	// what a node on shard 3 says of the request, with an echo of this node's clock: it answers
	auto says = [&](int from, const LaneRecord &rec) {
		Datagram d;
		d.from = from;
		d.stamp = Stamp{ Life{ 1, (uint32_t)from }, o.t += 1000000 };
		d.echo = Stamp{ Life{ 1, 1 }, o.t };
		d.self.shard = 3;
		d.self.loaded = true;
		computes(d, a);
		d.section.rec = rec;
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
	past_it.cache = 0;
	past_it.log_to = LogTo{ 0, EMPTY };
	says(3, at_the_step);
	asks();
	CHECK(o.net.asked(3, part) && !o.net.asked(3, sum) && !o.net.asked(7, sum) && !o.net.asked(7, part));
	says(7, past_it);
	asks();
	CHECK(o.net.asked(7, sum) && !o.net.asked(3, sum));
}

// The all-reduces of its own stage are asked for a step ahead, once the step it computes has their sums. Two stages of two
// shards, each stage's steps waiting at one all-reduce of its own: node 0, of stage 0's shard 0, computes the first step
// of a prompt of five and waits for the part of shard 1, which it asks for, and for nothing of the step after. The part
// come and the sum added, its step computed still, it asks for the next step's part, of a node that is to make it
TEST(node_asks_for_its_stages_sums_a_step_ahead)
{
	own_rounds = 1;
	OneNode o(block_layout(2, 2, 9, 1), 0);
	own_rounds = 0;
	const RequestId a{ 9, 1 };
	computes(o.said, a);
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 2, std::vector<int32_t>(10, 11) }));
	CHECK(o.compute.jobs.size() == 1 && o.compute.jobs[0].step == 0);
	if (o.compute.jobs.size() != 1)
		return;
	const Ticket step{ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 };
	o.node.input(o.t, Computed::partial(step, 0, std::vector<char>(8, 'm'), 8));
	const Name part = part_name(a, 1, 0, 0), next = part_name(a, 1, 0, 1);
	// which of them it asks for now, of the nodes of shard 1
	const auto asks = [&] {
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		std::set<Name> of;
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &k : d.asks)
				if ((to == 1 || to == 5) && (k.name.kind == Kind::part || k.name.kind == Kind::sum))
					of.insert(k.name);
		return of;
	};
	CHECK(o.node.record().step == 0);
	// the nodes of shard 1 answer: each computes the first step too
	const auto say = [&] {
		for (int from : { 1, 5 }) {
			Datagram d;
			d.from = from;
			d.stamp = Stamp{ Life{ 1, (uint32_t)from }, o.t += 1000000 };
			d.echo = Stamp{ Life{ 1, 1 }, o.t };
			d.self.shard = 1;
			d.self.loaded = true;
			computes(d, a);
			d.section.rec.prompt = true;
			d.section.rec.step = 0;
			o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
		}
	};
	say();
	const std::set<Name> first = asks();
	CHECK(first.count(part) && !first.count(next), std::format("{} asked", first.size()));
	o.piece(part, std::vector<char>(8, 'x'));
	o.node.input(o.t, Computed::sum(step, 0, std::vector<char>(8, 's')));
	CHECK(o.node.record().step == 0);
	say();
	const std::set<Name> then = asks();
	CHECK(then.count(next) && !then.count(part), std::format("{} asked", then.size()));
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
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	o.node.input(o.t, Computed::partial({ o.compute.epoch, 1, version, 0 }, head_round, std::vector<char>(8, 'm'), 8));
	const Name part = part_name(a, 2, head_round, 0), sum = sum_name(a, 1, head_round, 0);
	CHECK(!o.node.has(part));
	Datagram d;
	d.from = 7;
	d.stamp = Stamp{ Life{ 1, 7 }, o.t += 1000000 };
	d.echo = Stamp{ Life{ 1, 1 }, o.t };
	d.self.shard = 3;
	d.self.loaded = true;
	computes(d, a);
	d.section.rec.prompt = true;
	d.section.rec.cache = EMPTY;
	d.section.rec.step = 0;
	d.asks = { Ask{ part, 0, 0 } };
	d.asking = true;
	o.node.input(o.t, Arrived{ 7, encode(d, o.node.group) });
	// what it says to node 7 with no piece and no ask: how many times, and its KV cache as said last
	auto said_to_7 = [&] {
		std::pair<int, int32_t> s{ 0, NONE };
		for (const auto &[to, g] : o.net.sent)
			if (to == 7 && !g.piece && g.asks.empty())
				s = { s.first + 1, g.section.rec.cache };
		return s;
	};
	o.net.sent.clear();
	o.piece(sum, std::vector<char>(8, 's'));
	CHECK(said_to_7().first == 0 && !o.node.has(part));	// the ask waits: the step is not done
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, 0 }, StepResult{ true, 33 }));
	CHECK(said_to_7() == (std::pair<int, int32_t>{ 1, 0 }), std::format("said to node 7 {} times, its KV cache {}", said_to_7().first, said_to_7().second));
	bool gave = false;
	for (const auto &[to, g] : o.net.sent)
		gave = gave || (to == 7 && g.piece && g.piece->name == part);
	CHECK(!gave);
}

// ... and one kept for a node that goes on with another request goes: of the value, made later, nothing leaves for it
TEST(node_lets_go_an_ask_of_one_that_goes_on)
{
	for (const bool goes_on : { false, true }) {
		OneNode o(block_layout(2, 2, 9, 1), 2);
		const RequestId a{ 9, 1 }, b{ 10, 1 };
		o.begins(Request{ a, 4, 8, { 11 } });
		o.piece(handed_name(a, 0, 0), handed(11, 'a'));
		CHECK(o.compute.jobs.size() == 1);
		if (o.compute.jobs.size() != 1)
			return;
		const Name out = handed_name(a, 1, 0);
		Datagram d;	// node 3, of the same stage, asks for what the stage hands on
		d.from = 3;
		d.self.shard = 3;
		d.self.loaded = true;
		computes(d, a);
		d.asks = { Ask{ out, 0, 0 } };
		d.asking = true;
		const auto says = [&] {
			d.stamp = Stamp{ Life{ 1, 7 }, o.t += 1000000 };
			d.echo = Stamp{ Life{ 1, 1 }, o.t };
			o.node.input(o.t, Arrived{ 3, encode(d, o.node.group) });
		};
		says();
		d.asks.clear();
		if (goes_on)
			computes(d, b);
		says();
		o.net.sent.clear();
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, std::vector<char>(4, 'h')));
		CHECK(o.node.has(out));
		CHECK(std::any_of(o.net.sent.begin(), o.net.sent.end(), [&](const auto &s) { return s.first == 3 && s.second.piece && s.second.piece->name == out; }) == !goes_on);
	}
}

// Asks not kept (Settings::asks_kept 0): a node asks only nodes that may hold the value now, and one asked for what it
// lacks keeps nothing of the ask. The layout and the step of the test before: node 3 answers that it is at the step, its
// part not made; no ask waits with it for what it will do: the part is asked of shard 3's nodes each in its turn, and
// the sum looked for too, for no part of it is on its way. Node 7 says its step is made, so it holds the sum: the sum is
// asked of it
TEST(node_asks_not_kept)
{
	OneNode o(block_layout(2, 2, 9, 1), 2, with(&Settings::asks_kept, 0));
	const RequestId a{ 9, 1 };
	o.begins(Request{ a, 4, 8, { 11 } });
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
		computes(d, a);
		d.section.rec = rec;
		d.asks = asks;
		d.asking = !asks.empty();
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
	};
	LaneRecord at_the_step, past_it;
	at_the_step.prompt = past_it.prompt = true;
	at_the_step.cache = EMPTY;
	at_the_step.step = 0;
	past_it.cache = 0;
	past_it.log_to = LogTo{ 0, EMPTY };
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
	// lacked for longer than a poll period, the part is asked of one node an ask_again still, and looked for at no
	// other besides (no ask for what a node holds only: that is of an ask kept)
	bool held_only = false;
	int at_once = 0;
	for (const uint64_t until = o.t + 2 * ms_ns(o.set.poll_ms); o.t < until;) {
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		int of = 0;
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &k : d.asks) {
				held_only = held_only || k.ready;
				of += k.name == part;
			}
		at_once = std::max(at_once, of);
	}
	CHECK(!held_only && at_once <= 1, std::format("asked of {} at once", at_once));
	says(7, past_it);
	o.net.sent.clear();
	o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
	CHECK(o.net.asked(7, sum));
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

// Asked once, where asks are kept (Settings::asks_kept): node 2, on shard 2 of stage 1, lacks what stage 0 hands on of step 0 and shard 0's
// and shard 1's parts of the handoff; by the layout it takes the first two of node 0 and the third of node 1, which are
// to make them. It asks each by name. That a node heard its ask says nothing: node 0 says it keeps neither, and both are
// said again. Once each says that it keeps them, they wait there: not said again an answer's time later.
// Shard 0's part come and an answer's time gone by, the two made with it are late: asked for again,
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
		computes(d, a);
		d.section.rec.prompt = true;
		d.section.rec.cache = made ? 0 : EMPTY;
		if (made)
			d.section.rec.log_to = LogTo{ 0, 0 };
		d.section.rec.step = made ? NONE : 0;
		for (const auto &[n, k] : kept)
			d.answers.push_back(Answer{ n, false, 0, false, k });
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
	};
	auto asks = [&](OneNode &o, double ms) {
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(ms), Due{});
	};
	auto begin = [&](OneNode &o) {
		computes(o.said, a);
		o.hears();
		o.net.sent.clear();
		o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
		CHECK(o.net.asked(0, hidden) && o.net.asked(0, part0) && o.net.asked(1, part1));
	};
	{
		OneNode o(block_layout(2, 2, 9, 1), 2);
		begin(o);
		says(o, 0, 0, { { hidden, false }, { part0, false } });
		says(o, 1, 1, { { part1, true } });
		asks(o, o.set.ask_again_ms);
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

// What a node makes when it is asked waits at it as any other does. Node 2, of the last stage, computes step 0 and
// asks node 0 and node 1 for their shards' parts of the head's all-reduce. Node 0 says it keeps the ask: it is not
// said again an answer's time later, as node 1's is, of which nothing was said; and it is said again once a poll
// period. Shard 1's part come, shard 0's, made as it was of the one input, is late an answer's time after: asked for
// each time
TEST(node_asks_once_for_what_is_made_when_asked)
{
	OneNode o(block_layout(2, 2, 9, 1), 2);
	const RequestId a{ 9, 1 };
	const Name part0 = part_name(a, 0, head_round, 0), part1 = part_name(a, 1, head_round, 0);
	auto says = [&](int from, const std::vector<std::pair<Name, bool>> &kept) {
		Datagram d;
		d.from = from;
		d.stamp = Stamp{ Life{ 1, (uint32_t)from + 2 }, o.t += 1000000 };
		d.echo = o.net.last.at(from);
		d.self.shard = from;
		d.self.loaded = true;
		computes(d, a);
		d.section.rec.prompt = true;
		d.section.rec.cache = 0;
		d.section.rec.log_to = LogTo{ 0, 0 };
		for (const auto &[n, k] : kept)
			d.answers.push_back(Answer{ n, false, 0, false, k });
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
	};
	auto asks = [&](double ms) {
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(ms), Due{});
	};
	computes(o.said, a);
	o.hears();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	o.net.sent.clear();
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1 && o.net.asked(0, part0) && o.net.asked(1, part1));
	says(0, { { part0, true } });
	says(1, {});
	asks(o.set.ask_again_ms);
	CHECK(!o.net.asked(0, part0) && o.net.asked(1, part1));
	int said = 0;
	for (int k = 0; k < 30; k++) {	// a second and a half, node 0 answering each time it is asked
		says(0, o.net.asked(0, part0) ? std::vector<std::pair<Name, bool>>{ { part0, true } } : std::vector<std::pair<Name, bool>>{});
		asks(o.set.ask_again_ms);
		said += o.net.asked(0, part0);
	}
	CHECK(said >= 1 && said <= 3, std::format("said again {} times in {} ms", said, 30 * o.set.ask_again_ms));
	says(0, o.net.asked(0, part0) ? std::vector<std::pair<Name, bool>>{ { part0, true } } : std::vector<std::pair<Name, bool>>{});
	o.piece(part1, std::vector<char>(8, 'y'));
	asks(o.set.tick_ms);
	CHECK(!o.net.asked(0, part0));
	asks(o.set.ask_again_ms);
	CHECK(o.net.asked(0, part0));
	says(0, { { part0, true } });
	asks(o.set.ask_again_ms);
	CHECK(o.net.asked(0, part0));
}

// What waits at one node is said again together: node 0 keeps the ask for what stage 0 hands on from the first, and that
// for shard 0's part of the handoff half a poll period later. As the first one's period is over both are said again, in
// one datagram, and from then on each poll period in one. Node 0 said of each that it keeps it: so neither is said by
// name, but that the two are as before, with the digest of their names; node 0 answers that they are
TEST(node_says_again_together_what_waits_at_one_node)
{
	const RequestId a{ 9, 1 };
	const Name hidden = handed_name(a, 0, 0), part = part_name(a, 0, handoff_round, 0);
	OneNode o(block_layout(2, 2, 9, 1), 2);
	computes(o.said, a);
	o.hears();
	o.net.sent.clear();
	o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
	CHECK(o.net.asked(0, hidden) && o.net.asked(0, part));
	const uint64_t began = o.t, poll = o.node.times.poll;
	std::vector<std::string> said;	// of each datagram that says either again to node 0, after it keeps both: what of them
	std::optional<AsBefore> as_before;	// what node 0 was last told so
	while (o.t < began + 4 * poll) {
		// node 0 says it is there, and of what it was asked, that it keeps it
		const bool both = o.t > began + poll / 2;
		Datagram d;
		d.from = 0;
		d.stamp = Stamp{ Life{ 1, 2 }, o.t += 1000000 };
		d.echo = o.net.last.at(0);
		d.self.shard = 0;
		d.self.loaded = true;
		d.section.request = a;
		d.section.rec.prompt = true;
		d.section.rec.cache = EMPTY;
		d.section.rec.step = 0;
		if (o.net.asked(0, hidden))
			d.answers.push_back(Answer{ hidden, false, 0, false, true });
		if (o.net.asked(0, part))
			d.answers.push_back(Answer{ part, false, 0, false, both });
		if (as_before)
			d.as_before_answer = AsBefore::Answer{ true, as_before->digest };
		as_before.reset();
		o.node.input(o.t, Arrived{ 0, encode(d, o.node.group) });
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		for (const auto &[to, d] : o.net.sent) {
			const auto asks = [&](const Name &n) { return std::any_of(d.asks.begin(), d.asks.end(), [&](const Ask &x) { return x.name == n; }); };
			if (to == 0 && o.t > began + poll * 3 / 4 && (asks(hidden) || asks(part) || d.as_before)) {
				said.push_back(std::format("{}{}{}", asks(hidden) ? "h" : "", asks(part) ? "p" : "", d.as_before ? std::format("={}", d.as_before->count) : ""));
				if (d.as_before) {
					CHECK(d.as_before->digest == (name_digest(hidden) ^ name_digest(part)));
					as_before = d.as_before;
				}
			}
		}
	}
	std::string all;
	for (const std::string &s : said)
		all += s + " ";
	CHECK(all == "=2 =2 =2 ", all);
}

// That the asks are as before is answered otherwise than that they are, by the digest said, or not at all: they are
// said one by one next, and each answered; then, kept again by its word, they are as before the next time. Node 0 began
// again: it said of none in this life that it keeps it, and they are said by name
TEST(node_says_one_by_one_what_is_not_kept_as_before)
{
	const RequestId a{ 9, 1 };
	const Name hidden = handed_name(a, 0, 0), part = part_name(a, 0, handoff_round, 0);
	enum class Case { same, different, another, none, began_again };
	for (const Case c : { Case::same, Case::different, Case::another, Case::none, Case::began_again }) {
		OneNode o(block_layout(2, 2, 9, 1), 2);
		computes(o.said, a);
		o.hears();
		o.net.sent.clear();
		o.piece(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }));
		const uint64_t began = o.t, poll = o.node.times.poll;
		uint32_t life = 2;
		// node 0 says it is there; of what it was just asked, that it keeps it; and of what it was told as before, that
		const auto says = [&](std::optional<AsBefore::Answer> as_before) {
			Datagram d;
			d.from = 0;
			d.stamp = Stamp{ Life{ 1, life }, o.t += 1000000 };
			d.echo = o.net.last.at(0);
			d.self.shard = 0;
			d.self.loaded = true;
			d.section.request = a;
			d.section.rec.prompt = true;
			d.section.rec.cache = EMPTY;
			d.section.rec.step = 0;
			for (const Name &n : { hidden, part })
				if (o.net.asked(0, n))
					d.answers.push_back(Answer{ n, false, 0, false, true });
			d.as_before_answer = as_before;
			o.node.input(o.t, Arrived{ 0, encode(d, o.node.group) });
			o.net.sent.clear();
		};
		// what the node says to node 0 of the two an answer's time on: by name (h, p), or as before (= and how many)
		uint32_t digest = 0;
		const auto next = [&] {
			o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
			bool h = false, p = false;
			std::string s;
			for (const auto &[to, d] : o.net.sent)
				if (to == 0) {
					for (const Ask &q : d.asks) {
						h = h || q.name == hidden;
						p = p || q.name == part;
					}
					if (d.as_before) {
						s += std::format("={}", d.as_before->count);
						digest = d.as_before->digest;
					}
				}
			return std::string(h ? "h" : "") + (p ? "p" : "") + s;
		};
		const auto until_said = [&](uint64_t until) {
			std::string s;
			for (says({}); o.t < until && s.empty(); says({}))
				s = next();
			o.net.sent.clear();
			return s;
		};
		if (c == Case::began_again) {
			CHECK(until_said(began + poll / 2) == "");
			life = 3;
			const std::string s = until_said(began + poll);
			CHECK(s == "hp", s);
			CHECK(until_said(o.t + poll * 3 / 4) == "");
			const std::string then = until_said(o.t + poll);
			CHECK(then == "=2", then);	// (kept in this life, by its word)
			continue;
		}
		// (the loop answers what was asked by name, and clears what was sent: the last said is answered here)
		std::string s;
		while (o.t < began + 2 * poll && s.empty()) {
			says({});
			s = next();
		}
		CHECK(s == "=2" && digest == (name_digest(hidden) ^ name_digest(part)), s);
		says(c == Case::same ? AsBefore::Answer{ true, digest } : c == Case::different ? AsBefore::Answer{ false, digest } :
		     c == Case::another ? AsBefore::Answer{ true, digest ^ 1 } : std::optional<AsBefore::Answer>{});
		s = next();
		CHECK(s == (c == Case::same ? "" : "hp"), std::format("case {}: {}", (int)c, s));
		// ... kept by its word: nothing for a poll period, then as before again
		const std::string then = until_said(o.t + poll * 3 / 4);
		CHECK(then == "", std::format("case {}: {}", (int)c, then));
		const std::string again = until_said(o.t + poll);
		CHECK(again == "=2", std::format("case {}: {}", (int)c, again));
	}
}

// The asks a node left here, said to be as before: they are, if that is what is kept for it, so many and of that
// digest; each is kept on from then, as if said again. Else they are not, and none is. Node 3, of the same stage, left
// the ask for what the stage hands on, and says nothing more of it by name. Said as before each poll period, it is kept
// past the three periods an ask is, and given the value once made. Not said, or said as of two asks, or of another
// name, it is answered that it is other, and goes: of the value made then nothing leaves for it
TEST(node_keeps_on_the_asks_said_as_before)
{
	enum class Said { nothing, as_it_is, of_two, of_another };
	for (const Said said : { Said::nothing, Said::as_it_is, Said::of_two, Said::of_another }) {
		OneNode o(block_layout(2, 2, 9, 1), 2);
		const RequestId a{ 9, 1 };
		o.begins(Request{ a, 4, 8, { 11 } });
		o.piece(handed_name(a, 0, 0), handed(11, 'a'));
		CHECK(o.compute.jobs.size() == 1);
		if (o.compute.jobs.size() != 1)
			return;
		const Name out = handed_name(a, 1, 0);
		Datagram d;
		d.from = 3;
		d.self.shard = 3;
		d.self.loaded = true;
		computes(d, a);
		d.asking = true;
		// node 3 says it; what it is answered of the asks as before
		const auto says = [&] {
			d.stamp = Stamp{ Life{ 1, 7 }, o.t += 1000000 };
			d.echo = Stamp{ Life{ 1, 1 }, o.t };
			o.net.sent.clear();
			o.node.input(o.t, Arrived{ 3, encode(d, o.node.group) });
			std::optional<AsBefore::Answer> s;
			for (const auto &[to, g] : o.net.sent)
				if (to == 3 && g.as_before_answer)
					s = g.as_before_answer;
			return s;
		};
		d.asks = { Ask{ out, 0, 0 } };
		CHECK(!says());
		d.asks.clear();
		const AsBefore kept{ 1, name_digest(out) };
		if (said != Said::nothing)
			d.as_before = said == Said::as_it_is ? kept : said == Said::of_two ? AsBefore{ 2, kept.digest } : AsBefore{ 1, kept.digest ^ 1 };
		for (int k = 0; k < 4; k++) {	// (four poll periods: an ask is kept three)
			for (const uint64_t until = o.t + o.node.times.poll; o.t < until;)
				o.node.input(o.t += o.node.times.tick, Due{});
			const std::optional<AsBefore::Answer> s = says();
			CHECK(s.has_value() == (said != Said::nothing), std::to_string((int)said));
			CHECK(!s || (s->same == (said == Said::as_it_is) && s->digest == d.as_before->digest), std::to_string((int)said));
		}
		o.net.sent.clear();
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, std::vector<char>(4, 'h')));
		CHECK(o.node.has(out));
		const bool given = std::any_of(o.net.sent.begin(), o.net.sent.end(), [&](const auto &s) { return s.first == 3 && s.second.piece && s.second.piece->name == out; });
		CHECK(given == (said == Said::as_it_is), std::to_string((int)said));
	}
}

// The ask is left with the node that is to make the value, and the value is looked for of the others all the same: at once
// and one an answer's time after another if that node is behind others of its stage, by what they and those of the stages
// after it said of how far they are, or by the last token made; one a poll period, from a poll period on, if it is as far as
// any or a step before. A long prompt's tokens, had from the start, say nothing of it. Node 3 of the last stage has made the
// steps before the one it lacks what stage 0 hands on of; node 2 is its counterpart. Nodes 0, 4, 6 and 8 may hold the value;
// nodes 1, 5 and 7, of its own shard and likelier to, are asked together once a poll period
TEST(node_looks_for_a_value_as_fast_while_its_ask_is_left_with_one_behind)
{
	struct Case {
		const char *what;
		int32_t step, cache, other = NONE;	// the step lacked; node 2's KV cache; node 4's
		bool token = false;			// the first token is in its header
		bool behind;
	};
	const RequestId a{ 9, 1 };	// a prompt of five steps
	for (const Case &c : { Case{ .what = "it began again", .step = 4, .cache = EMPTY, .behind = true }, Case{ .what = "as far as the node that asks", .step = 4, .cache = 3, .behind = false },
			       Case{ .what = "all begin", .step = 0, .cache = EMPTY, .behind = false }, Case{ .what = "another a step on", .step = 0, .cache = EMPTY, .other = 0, .behind = false },
			       Case{ .what = "another steps on", .step = 0, .cache = EMPTY, .other = 2, .behind = true },
			       Case{ .what = "a token is made", .step = 0, .cache = EMPTY, .token = true, .behind = true } }) {
		const Name n = handed_name(a, 0, c.step);
		OneNode o(block_layout(2, 1, 9, 1), 3);
		o.begins(Request{ a, 4, 2, std::vector<int32_t>(10, 11) });
		if (c.token) {
			o.said.requests.front().tokens = 1;
			o.hears();
			o.piece(token_name(a, 4), std::vector<char>{ 33, 0, 0, 0 });
		}
		std::vector<char> two(20, 'a');	// (a step of two tokens: how many, which, what the stage hands on of them)
		const int32_t of[] = { 2, 11, 11 };
		memcpy(two.data(), of, sizeof(of));
		for (int32_t i = 0; i < c.step; i++) {
			o.piece(handed_name(a, 0, i), two);
			CHECK(o.compute.jobs.size() == (size_t)i + 1 && o.compute.jobs.back().step == i);
			if (o.compute.jobs.size() != (size_t)i + 1)
				return;
			const Ticket step{ o.compute.epoch, 1, o.compute.jobs.back().kv_cache_version, i };
			o.node.input(o.t, Computed::hidden(step, std::vector<char>(4, 'h')));
			o.node.input(o.t, Computed::done(step, StepResult{}));
			o.writes();
		}
		// a node of stage 0 says how far it is, and node 2 answers that it keeps the ask
		const auto says = [&](int x, int32_t cache) {
			Datagram d;
			d.from = x;
			d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000000 };
			if (const auto last = o.net.last.find(x); last != o.net.last.end())
				d.echo = last->second;
			d.self.shard = 0;
			d.self.loaded = true;
			computes(d, a);
			d.section.rec.prompt = true;
			d.section.rec.cache = cache;
			if (x == 2)
				d.answers = { Answer{ n, false, 0, false, true } };
			o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
		};
		if (c.other != NONE)
			says(4, c.other);
		says(2, c.cache);
		const uint64_t began = o.t, poll = o.node.times.poll, tick = ms_ns(o.set.ask_again_ms);
		// from when the others are asked for it, and of whom: each time one of nodes 0, 4, 6 and 8, or the nodes of its own
		// shard; each with nothing to keep of the ask
		std::vector<std::pair<uint64_t, int>> asked;
		while (o.t < began + 3 * poll + poll / 2) {
			o.net.sent.clear();
			o.node.input(o.t += tick, Due{});
			for (const auto &[to, d] : o.net.sent)
				for (const Ask &ask : d.asks)
					if (ask.name == n && to != 2) {
						asked.emplace_back(o.t - began, to);
						CHECK(ask.ready);
					}
			std::set<int> spoken_to;	// each answers; the others say nothing of the request
			for (const auto &[to, d] : o.net.sent)
				spoken_to.insert(to);
			for (int x : spoken_to)
				if (x == 2)
					says(2, c.cache);
				else if (x == o.last) {
					o.said.echo = o.net.last.at(x);
					o.hears();
				} else
					o.answers(x, x % 2);
		}
		std::vector<uint64_t> others, own;	// when each was: of nodes 0, 4, 6 and 8; of node 5, of its own shard
		std::set<int> which;
		for (const auto &[t, x] : asked) {
			if (x % 2 == 0)
				others.push_back(t), which.insert(x);
			else if (x == 5)
				own.push_back(t);
		}
		const std::string found = std::format("{}: {} of the others asked, the first after {} ms", c.what, others.size(), others.empty() ? 0 : others[0] / 1000000);
		if (c.behind)
			CHECK(others.size() > 20 && others[0] <= 2 * o.node.times.ask_again({}) && others[3] <= 6 * o.node.times.ask_again({}) && which == (std::set<int>{ 0, 4, 6, 8 }) &&
			      own.size() <= 4, found);
		else
			CHECK(others.size() >= 2 && others.size() <= 3 && which.size() == others.size() && others[0] >= poll - tick && others[0] <= poll + 2 * tick && own.size() <= 3, found);
	}
}

// Its counterpart by the layout says nothing: it is asked for the value all the same, whichever other answers, and passed
// an answer's time after; the next is asked, and so on. Node 3 of the last stage's shard takes them of node 2 by the
// layout, and node 4 answers
TEST(node_passes_a_counterpart_that_never_answered)
{
	OneNode o(block_layout(2, 1, 9, 1), 3);
	const RequestId a{ 9, 1 };
	const Name n = handed_name(a, 0, 0), then = handed_name(a, 0, 1);
	computes(o.said, a);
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
	computes(p.said, a);
	p.hears();
	Datagram d;	// node 4 is at the first step
	d.from = 4;
	d.stamp = Stamp{ Life{ 1, 6 }, p.t += 1000000 };
	d.echo = Stamp{ p.node.evidence().life, p.t - 500 };
	d.self.shard = 0;
	d.self.loaded = true;
	computes(d, a);
	d.section.rec.prompt = true;
	d.section.rec.step = 0;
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
// that answer are asked for two ranges for each of them, none another's, an answer's time after (one that was asked for a
// range before it answered has one fewer of them, for what it gave nothing of went to another)
TEST(node_pulls_of_all_that_hold_a_shard)
{
	OneNode o(block_layout(2, 1, 11, 1), 0, {}, true, {}, 12 * Terms{}.range_bytes);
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
	CHECK(at_once == (std::set<int32_t>{ 0, 1, 2, 3, 4, 5 }) && of.size() == 3 && of[4].size() + of[6].size() + of[8].size() == 6 &&
	      std::all_of(of.begin(), of.end(), [](const auto &kv) { return kv.second.size() >= 1 && kv.second.size() <= 3; }),
	      std::format("{} {} {}", of[4].size(), of[6].size(), of[8].size()));
}

// No more nodes give a shard's ranges at once than the link down takes links up, and a node asked counts as one until
// what it was asked for is void: seven nodes hold the shard, five are asked. One of the five says it holds none of what
// it was asked for: its ranges go to the other four, and to neither of the two that have no slot, for what it handed
// its link before it said so may be on its way. Asked no more, a node counts until nothing more of what it was asked
// for comes (Timing::slot_void), and no sooner: node 0 of another group asks node 2 for its shard's one range
TEST(node_asks_no_more_nodes_for_ranges_than_its_link_down_takes)
{
	OneNode o(block_layout(2, 1, 17, 1), 0, {}, true, {}, 24 * Terms{}.range_bytes);
	o.hears();
	const std::vector<int> there{ 2, 4, 6, 8, 10, 12, 14 };
	for (int x : there)
		o.answers(x, 0);
	const auto ranges = [&] {	// by node: the ranges asked of it at the node's next ask
		std::map<int, std::set<int32_t>> of;
		o.net.sent.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &k : d.asks)
				if (k.name.kind == Kind::weights)
					of[to].insert(k.name.step);
		return of;
	};
	const auto has_none = [&](int x, const std::set<int32_t> &of) {	// node x answers that it holds none of them
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		d.self.shard = 0;
		for (int32_t r : of)
			d.answers.push_back(Answer{ weights_name(0, r) });
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
	};
	const std::map<int, std::set<int32_t>> first = ranges();
	CHECK(first.size() == 5 && o.node.slots_taken() == 5, std::format("{} nodes asked, {} slots taken", first.size(), o.node.slots_taken()));
	if (first.size() != 5)
		return;
	const int left = first.begin()->first;
	has_none(left, first.at(left));
	bool to_the_others = false;
	for (int k = 0; k < 2; k++) {
		const std::map<int, std::set<int32_t>> of = ranges();
		const auto without_a_slot = std::count_if(of.begin(), of.end(), [&](const auto &kv) { return !first.count(kv.first); });
		CHECK(without_a_slot == 0, std::format("{} asked that had no slot", without_a_slot));
		for (const auto &[x, rs] : of)
			for (int32_t r : first.at(left))
				to_the_others = to_the_others || (x != left && rs.count(r));
	}
	CHECK(to_the_others && o.node.slots_taken() == 5, std::format("{} slots taken", o.node.slots_taken()));

	OneNode silent(block_layout(2, 1, 5, 1), 0, {}, true, {}, 2 * piece_bytes);
	silent.hears();
	silent.answers(2, 0);
	silent.node.input(silent.t += ms_ns(silent.set.ask_again_ms), Due{});
	const Name range = weights_name(0, 0);
	CHECK(silent.net.asked(2, range) && silent.node.slots_taken() == 1, std::format("{} slots taken", silent.node.slots_taken()));
	// (it is asked on while it counts as answering; the time runs from the last ask)
	const uint64_t slot_void = silent.node.times.slot_void(silent.node.env.terms.link);
	uint64_t asked_at = silent.t;
	bool taken = true;
	int ticks = 0;
	for (; silent.t + silent.node.tick_ns() < asked_at + slot_void && ticks < 1000; ticks++) {
		silent.net.sent.clear();
		silent.node.input(silent.t += silent.node.tick_ns(), Due{});
		if (silent.net.asked(2, range))
			asked_at = silent.t;
		taken = taken && silent.node.slots_taken() == 1;
	}
	silent.net.sent.clear();
	silent.node.input(silent.t = asked_at + slot_void, Due{});
	CHECK(taken && ticks < 1000 && !silent.net.asked(2, range) && silent.node.slots_taken() == 0, std::format("{} slots taken after {} ticks", silent.node.slots_taken(), ticks));
}

// The one node that holds a shard's weights says it holds them not (its storage emptied since): the turn is over at once,
// and the next begins an answer's time after the node was asked, not at once
TEST(node_begins_a_turn_an_answers_time_after)
{
	OneNode o(block_layout(2, 1, 5, 1), 1, {}, true);
	const Name w = weights_name(1, 0);
	const auto says = [&](const std::vector<Answer> &answers) {
		Datagram d;
		d.from = 3;
		d.stamp = Stamp{ Life{ 1, 7 }, o.t += 1000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 500 };
		d.self.shard = 1;
		d.self.loaded = true;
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

// What is only one more copy begins no new range while more is wanted that comes down in bulk: node 2, whose storage is
// to hold a shard's weights it is not on, asks for two ranges at once of each node that holds them; once a node of its stage has
// its log put further than its own steps ask for, it asks on for those and no other, though one of them came, until its
// log is filled as far
TEST(node_asks_for_one_more_copy_when_nothing_else_comes)
{
	const Layout two = block_layout(2, 2, 9, 2);
	OneNode o(two, 2, {}, false, {}, 8 * Terms{}.range_bytes);
	const int32_t q = *two.stores[2].begin() == 2 ? *two.stores[2].rbegin() : *two.stores[2].begin();
	const RequestId a{ 9, 1 };
	o.begins(Request{ a, 40, 8, { 11 } });
	std::set<Name> log;		// what it asked to fill its log with
	const auto ranges = [&] {
		std::map<int32_t, Class> out;
		o.net.sent.clear();
		log.clear();
		o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &k : d.asks)
				if (k.name.kind == Kind::weights) {
					CHECK(k.name.at == q);
					out[k.name.step] = k.of;
				} else if (k.of == Class::bulk)
					log.insert(k.name);
		for (int32_t x = 0; x < o.last; x++)	// (the two on that shard are there)
			if (two.home(x) == q)
				o.answers(x, q);
		return out;
	};
	const auto comes = [&](int32_t r) {
		o.piece(weights_name(q, r), std::vector<char>(4, 'w'));
		o.node.input(o.t, Stored::range_written(weights_name(q, r)));
	};
	const auto mate_says = [&](int32_t to) {	// node 6, on shard 2 too, whose storage holds the same: its log is put through step `to`
		Datagram d;
		d.from = 6;
		d.stamp = Stamp{ Life{ 1, 16 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		d.self.shard = 2;
		d.self.loaded = true;
		d.section = o.said.section;
		d.section.rec.cache = to;
		d.section.rec.log_to = LogTo{ to, to };
		o.node.input(o.t, Arrived{ 6, encode(d, o.node.group) });
	};
	const auto copies = [](int32_t from, int32_t to) {
		std::map<int32_t, Class> out;
		for (int32_t r = from; r <= to; r++)
			out[r] = Class::spare;
		return out;
	};
	mate_says(EMPTY);
	CHECK(ranges() == copies(0, 1));	// (the two on that shard not heard yet)
	comes(0);
	CHECK(ranges() == copies(1, 6));
	mate_says(3);
	CHECK(o.net.asked(6, handed_name(a, 0, 3)));
	comes(1);
	CHECK(ranges() == copies(2, 6) && !log.empty());
	for (const Name &n : std::set<Name>(log)) {
		CHECK(n.step == 2 || n.step == 3);
		o.piece(n, n.kind == Kind::handed ? handed(11, 'h') : std::vector<char>(4, 's'));
	}
	o.writes();
	CHECK(ranges() == copies(2, 7) && log.empty());
}

// The first copy of a shard's weights goes before the others: node 4, its storage emptied, on shard 0 with nodes 0, 2, 6 and
// 8; node 1 has shard 0's weights besides its own shard's and gives them. Others of its shard have them: what it pulls is
// one more copy. None of them has, but nodes 0 and 2 are to pull them as well: one more copy. Those two gone, its is the
// first
TEST(node_pulls_the_first_copy_before_others)
{
	OneNode o(block_layout(2, 1, 11, 1), 4, {}, true, {}, 12 * Terms{}.range_bytes);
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

// A value's last window: what stage 0 hands on of step 0, four pieces, is asked for whole, one window. Half of it come,
// a window with more to come past it is asked on at once, the rest and as much again; this one has nothing past it: it
// is not asked for again then
TEST(node_asks_a_last_window_once)
{
	{
		OneNode o(block_layout(2, 1, 5, 1), 1);
		const RequestId a{ 5, 1 };
		o.begins(Request{ a, 4, 8, { 11 } });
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
		CHECK(!asked_again());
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
	auto heard_of = [&](OneNode &o) {
		computes(o.said, a);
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
			heard_of(o);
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
		heard_of(o);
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
		heard_of(o);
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
		heard_of(o);
		comes(o, parity_at(request_name(a), encode_request(Request{ a, 4, 8, { 11 } }), 0, 1));
		CHECK(o.node.record().prompt && o.unused() == 0);
	}
}

// What was lost on its way is known by what came after it, a jitter's span on (4 ms), and asked for as lost at once, not
// an answer's time after the last piece. A parity come with two of its run missing: those two, and nothing else. They
// come meanwhile: nothing. The first piece of what a node made later come of it: what it made before and said it keeps
// the ask for, all of it. Not if it did not say so (it may give it only now); nor if the piece came of another node
TEST(node_asks_for_what_was_lost)
{
	const RequestId a{ 5, 1 };
	const Name hidden = handed_name(a, 0, 0), next = handed_name(a, 0, 1);
	const uint32_t P = piece_bytes;
	std::vector<char> bytes = handed(11, 'a');
	for (size_t k = bytes.size(); k < 3 * P + 100; k++)
		bytes.push_back((char)(k * 31 + k / 7));
	const auto comes = [&](OneNode &o, int from, const Piece &p) { o.node.input(o.t, Arrived{ from, encode_piece(p, from, o.node.group) }); };
	// the asks for a name said since, as lost, by whom they were asked of: each its bytes
	const auto lost = [&](const OneNode &o, const Name &n) {
		std::string s;
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &q : d.asks)
				if (q.name == n && q.lost)
					s += std::format("{}:{}+{} ", to, q.off / P, q.len / P);
		return s;
	};
	const auto on = [&](OneNode &o, double ms) {
		o.node.input(o.t += ms_ns(ms), Due{});
		return lost(o, hidden);
	};
	{	// a parity, two of its run missing
		OneNode o;
		o.begins(Request{ a, 4, 8, { 11 } });
		o.answers(0, 0);
		comes(o, 0, piece_at(hidden, bytes, 0));
		comes(o, 0, piece_at(hidden, bytes, 3 * P));
		o.net.sent.clear();
		comes(o, 0, parity_at(hidden, bytes, 0, 4));
		CHECK(on(o, 3) == "", lost(o, hidden));
		CHECK(on(o, 1.5) == "0:1+2 ", lost(o, hidden));
		CHECK(on(o, 5) == "0:1+2 ", lost(o, hidden));	// (once)
	}
	{	// ... one of them come within the span: the parity makes the other
		OneNode o;
		o.begins(Request{ a, 4, 8, { 11 } });
		o.answers(0, 0);
		comes(o, 0, piece_at(hidden, bytes, 0));
		comes(o, 0, piece_at(hidden, bytes, 3 * P));
		o.net.sent.clear();
		comes(o, 0, parity_at(hidden, bytes, 0, 4));
		o.t += ms_ns(2);
		comes(o, 0, piece_at(hidden, bytes, 2 * P));
		CHECK(o.compute.jobs.size() == 1 && on(o, 3) == "" && on(o, 5) == "");
	}
	// node 0 answers the asks: that it keeps them, or only that it heard
	const auto answers = [&](OneNode &o, bool keeps) {
		CHECK(o.net.asked(0, hidden) && o.net.asked(0, next));
		Datagram d;
		d.from = 0;
		d.stamp = Stamp{ Life{ 1, 10 }, o.t += 1000000 };
		d.echo = o.net.last.at(0);
		d.self.shard = 0;
		d.self.loaded = true;
		computes(d, a);
		if (keeps)
			d.answers = { Answer{ hidden, false, 0, false, true }, Answer{ next, false, 0, false, true } };
		o.node.input(o.t, Arrived{ 0, encode(d, o.node.group) });
		o.net.sent.clear();
	};
	{	// what its counterpart made after it came first
		OneNode o;
		o.begins(Request{ a, 4, 8, { 11 } });
		answers(o, true);
		comes(o, 0, piece_at(next, handed(12, 'b'), 0));
		CHECK(on(o, 3) == "", lost(o, hidden));
		CHECK(on(o, 1.5).starts_with("0:0+"), lost(o, hidden));	// (from its start: a window)
		CHECK(on(o, 5) == on(o, 0));	// (once)
	}
	{	// ... and it had not said that it keeps the ask
		OneNode o;
		o.begins(Request{ a, 4, 8, { 11 } });
		answers(o, false);
		comes(o, 0, piece_at(next, handed(12, 'b'), 0));
		CHECK(on(o, 3) == "" && on(o, 5) == "", lost(o, hidden));
	}
	{	// ... or the piece came of a node it was not asked of
		OneNode o;
		o.begins(Request{ a, 4, 8, { 11 } });
		answers(o, true);
		comes(o, 2, piece_at(next, handed(12, 'b'), 0));
		CHECK(on(o, 3) == "" && on(o, 5) == "", lost(o, hidden));
	}
}

// The pieces a node gives are followed by their parity (Settings::parity). Node 2, on the last stage, asked for what its
// stage hands on of step 0, four pieces: the four, then the parity of the four, which with three of them makes the
// fourth. Asked for the request, one piece: the piece, and the piece again. Without the setting, the pieces alone. The
// parities are the words of an optimization it says, its asks not kept (Node::Counts): two, or none
TEST(node_gives_a_parity)
{
	const uint32_t P = piece_bytes;
	for (int parity : { 0, 1 }) {
		Settings set = with(&Settings::parity, parity);
		set.asks_kept = 0;
		OneNode o(block_layout(2, 2, 9, 1), 2, set);
		const RequestId a{ 9, 1 };
		const Name handed_on = handed_name(a, 1, 0);
		o.begins(Request{ a, 4, 8, { 11 } });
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
		CHECK(o.node.has(handed_on));
		// node 3 asks, and takes what the node sends it by the ticks after
		auto asked = [&](const Name &n) {
			Datagram d;
			d.from = 3;
			d.stamp = Stamp{ Life{ 1, 3 }, o.t += 1000000 };
			d.echo = Stamp{ Life{ 1, 1 }, o.t };
			d.self.shard = 3;
			d.self.loaded = true;
			computes(d, a);
			d.section.rec.prompt = true;
			d.asks = { Ask{ n, 0, 0 } };
			d.asking = true;
			o.net.sent.clear();
			o.node.input(o.t, Arrived{ 3, encode(d, o.node.group) });
			o.reads_headers();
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
		CHECK(o.node.counts().optimization_words == (uint64_t)(2 * parity), std::to_string(o.node.counts().optimization_words));
	}
}

// The words that are an optimization's are counted as they are said (Counts::optimization_words), each once: that asks are
// as before, and the answer to that; that what is asked was lost; that an ask is kept; an ask only for what is held now, of
// what a step waits for; a parity. What the core says is not: its asks and answers, nor its asks only for what is held now,
// of a range of the weights, which take a slot of the link down. Those of the asks kept are counted apart, and the
// parities; that what is asked was lost is said for either, and is in neither count
TEST(node_counts_the_words_of_its_optimizations)
{
	struct Words {
		int as_before = 0, as_before_answer = 0, lost = 0, kept = 0, held_now = 0, parity = 0;
		int slots = 0;	// (the core's: held now, of what takes a slot)
		uint64_t all() const { return (uint64_t)(as_before + as_before_answer + lost + kept + held_now + parity); }
	};
	const auto said = [](const OneNode &o) {	// by all it sent
		Words w;
		for (const auto &[to, d] : o.net.sent) {
			if (d.piece) {
				w.parity += d.piece->parity != 0;
				continue;
			}
			w.as_before += d.as_before.has_value();
			w.as_before_answer += d.as_before_answer.has_value();
			for (const Ask &a : d.asks) {
				w.lost += a.lost;
				w.held_now += a.ready && a.of == Class::step;
				w.slots += a.ready && a.of != Class::step;
			}
			for (const Answer &s : d.answers)
				w.kept += s.kept;
		}
		return w;
	};
	const auto counted = [&](const OneNode &o) {
		const Words w = said(o);
		const Node::Counts c = o.node.counts();
		CHECK(c.kept_ask_words == w.all() - (uint64_t)(w.lost + w.parity) && c.parity_words == (uint64_t)w.parity, std::format("{} of the asks kept, {} parities", c.kept_ask_words, c.parity_words));
		return c.optimization_words;
	};
	const RequestId a{ 9, 1 };
	{	// it pulls its shard's weights
		OneNode o(block_layout(2, 1, 5, 1), 1, {}, true);
		o.hears();
		for (int k = 0; k < 10; k++)
			o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{});
		const Words w = said(o);
		CHECK(w.slots > 0 && w.all() == 0 && counted(o) == 0, std::format("{} of slots, {} said, {} counted", w.slots, w.all(), counted(o)));
	}
	// a node on its home shard says that it computes the request, with what the test adds
	const auto says = [&](OneNode &o, int x, Datagram d) {
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 2 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t };
		d.self.shard = x % o.layout.S;
		d.self.loaded = true;
		computes(d, a);
		d.section.rec.prompt = true;
		d.section.rec.cache = EMPTY;
		d.section.rec.step = 0;
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
	};
	{	// node 3 leaves an ask with it, says it is as before, and is given the value
		OneNode o(block_layout(2, 2, 9, 1), 2);
		o.begins(Request{ a, 4, 8, { 11 } });
		o.piece(handed_name(a, 0, 0), handed(11, 'a'));
		CHECK(o.compute.jobs.size() == 1 && said(o).all() == 0 && counted(o) == 0);
		const Name out = handed_name(a, 1, 0);
		Datagram d;
		d.asking = true;
		d.asks = { Ask{ out, 0, 0 } };
		says(o, 3, d);
		CHECK(said(o).kept == 1 && counted(o) == 1);
		d.asks.clear();
		d.as_before = AsBefore{ 1, name_digest(out) };
		says(o, 3, d);
		CHECK(said(o).as_before_answer == 1 && counted(o) == 2);
		o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, o.compute.jobs[0].kv_cache_version, 0 }, std::vector<char>(4, 'h')));
		for (int k = 0; k < 4; k++)
			o.node.input(o.t += ms_ns(o.set.tick_ms), Due{});
		CHECK(said(o).parity == 1 && said(o).all() == 3 && counted(o) == 3, std::format("{} said, {} counted", said(o).all(), counted(o)));
	}
	{	// it leaves its asks with node 2 for more than a poll period, looks for them besides, and loses pieces of one
		OneNode o(block_layout(2, 1, 9, 1), 3);
		o.begins(Request{ a, 4, 8, { 11 } });
		const Name hidden = handed_name(a, 0, 0), next = handed_name(a, 0, 1);
		CHECK(o.net.asked(2, hidden) && o.net.asked(2, next) && said(o).all() == 0 && counted(o) == 0);
		size_t heard = 0;	// (of what it sent: node 2 answers each ask by name, that it keeps it; the others, that they are there)
		for (const uint64_t until = o.t + 2 * o.node.times.poll; o.t < until; o.node.input(o.t += ms_ns(o.set.ask_again_ms), Due{})) {
			Datagram d;
			std::set<int> others;
			for (; heard < o.net.sent.size(); heard++) {
				const auto &[to, s] = o.net.sent[heard];
				if (to != 2)
					others.insert(to);
				else
					for (const Ask &q : s.asks)
						d.answers.push_back(Answer{ q.name, false, 0, false, true });
			}
			says(o, 2, d);
			for (int x : others)
				o.answers(x, x % o.layout.S);
		}
		CHECK(said(o).as_before > 0 && said(o).held_now > 0 && said(o).lost == 0, std::format("{} as before, {} held now", said(o).as_before, said(o).held_now));
		CHECK(counted(o) == said(o).all(), std::format("{} said, {} counted", said(o).all(), counted(o)));
		std::vector<char> bytes = handed(11, 'a');
		bytes.resize(3 * piece_bytes + 100, 'b');
		for (const Piece &p : { piece_at(hidden, bytes, 0), piece_at(hidden, bytes, 3 * piece_bytes), parity_at(hidden, bytes, 0, 4) })
			o.node.input(o.t, Arrived{ 2, encode_piece(p, 2, o.node.group) });
		o.node.input(o.t += ms_ns(5), Due{});
		CHECK(said(o).lost > 0 && counted(o) == said(o).all(), std::format("{} said, {} counted", said(o).all(), counted(o)));
	}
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
	o.begins(Request{ a, 4, 8, { 11 } });
	o.piece(handed_name(a, 1, 0), handed(11, 'a'));
	CHECK(o.compute.jobs.size() == 1);
	if (o.compute.jobs.size() != 1)
		return;
	const uint32_t version = o.compute.jobs[0].kv_cache_version;
	const Name in = handed_name(a, 1, 0), out = handed_name(a, 2, 0);
	const LogId log{ a, 2 };
	o.node.input(o.t, Computed::hidden({ o.compute.epoch, 1, version, 0 }, std::vector<char>(4, 'h')));
	CHECK(o.node.has(in) && o.node.has(out));
	o.node.input(o.t, Computed::done({ o.compute.epoch, 1, version, 0 }, StepResult{}));
	CHECK(!o.node.has(in) && !o.node.has(out) && o.storage.log_reads.empty());
	CHECK(o.storage.logged == (std::vector<std::pair<LogId, Name>>{ { log, in }, { log, out } }));
	o.node.input(o.t, Computed::kv_cache_lost({ o.compute.epoch, 1, version }));
	CHECK(o.storage.log_reads == (std::vector<std::pair<LogId, Name>>{ { log, in } }));
	o.node.input(o.t, Stored::log_read(log, in, true, handed(11, 'a')));
	CHECK(o.node.has(in) && !o.node.has(out));
	Datagram mate;
	mate.from = 2;
	mate.stamp = Stamp{ Life{ 1, 2 }, o.t += 1000000 };
	mate.echo = Stamp{ Life{ 1, 1 }, o.t };
	mate.self.shard = 2;
	mate.self.loaded = true;
	computes(mate, a);
	mate.section.rec.prompt = true;
	mate.section.rec.cache = 0;
	o.node.input(o.t, Arrived{ 2, encode(mate, o.node.group) });
	o.lose({ 0, 4, 5, 7 });
	mate.stamp.t = o.t += 1000000;	// (it leaves on a word said since it was matched)
	mate.echo.t = o.t - 1;
	o.node.input(o.t, Arrived{ 2, encode(mate, o.node.group) });
	CHECK(o.node.shard() == 0 && o.node.counts().moves == 1);
	CHECK(!o.node.has(in) && !o.node.has(out));
	o.said.asks = { Ask{ out, 0, 0 } };
	o.hears();
	CHECK(o.storage.log_reads.size() == 2 && o.storage.log_reads.back().second == out);
	// its entry in the roster has it asked for stage 2's: by the log its storage holds, whatever its process has made.
	// Another process of it, on its home shard, has the same: of a log with a shard's own part of the handoff that
	// shard, of one with none the stage's first; of its own stage's log nothing, whose nodes are asked anyway
	CHECK(o.node.roster().entry(6)->left == std::vector<int32_t>{} && o.node.roster().entry(6)->shard == 0);
	const Layout two = block_layout(3, 2, 13, 1);
	OneNode p(two, 6, {}, false,
		  { StoredLog{ LogId{ a, 0 }, { handed_name(a, 0, 0) } }, StoredLog{ LogId{ a, 1 }, { handed_name(a, 0, 0), part_name(a, 3, handoff_round, 0) } },
		    StoredLog{ LogId{ a, 2 }, { handed_name(a, 1, 0) } } });
	p.hears();
	CHECK(p.node.roster().entry(6) && p.node.roster().entry(6)->left == (std::vector<int32_t>{ 3, 4 }));
}

// The turn in which a node speaks of the requests to another is kept with what it heard of that node. To a node it has
// neither heard nor asked yet it keeps none: its first datagram to that node speaks of the first in turn and so does
// the second, and from then on each speaks of the next. Three requests here, the node computes the second: the turns
// go between the first and the third
TEST(node_speaks_in_turn_from_the_second_time)
{
	const RequestId a{ 100, 3 }, b{ 101, 1 }, c{ 102, 5 };
	OneNode o(block_layout(2, 1, 5, 1), 1, {}, false, { StoredLog{ { a, 1 }, {} }, StoredLog{ { b, 1 }, {} }, StoredLog{ { c, 1 }, {} } });
	CHECK(o.node.request() == b);
	for (int k = 0; k < 200; k++)	// it asks and meets the others, none of which says a word
		o.node.input(o.t += o.node.tick_ns(), Due{});
	std::map<int, std::vector<int32_t>> in_turn;	// by node spoken to: the requester spoken of first in each datagram
	for (const auto &[to, d] : o.net.sent)
		if (!d.piece && !d.requests.empty())
			in_turn[to].push_back(d.requests.front().request.requester);
	int spoken_thrice = 0;
	for (const auto &[to, turns] : in_turn) {
		CHECK(turns[0] == a.requester && (turns.size() < 2 || turns[1] == a.requester), std::format("to node {}", to));
		for (size_t k = 2; k < turns.size(); k++)
			CHECK(turns[k] == (k % 2 ? a.requester : c.requester), std::format("to node {}, datagram {}", to, k));
		spoken_thrice += turns.size() >= 3;
	}
	CHECK(spoken_thrice >= 1);
}

// A node speaks of three requests at most, each once: whoever it speaks to hears each time of the one it computes, and of
// the others in turn, those before the next; and what became of the one the other computes, or spoke of last. What is new
// comes first. It speaks of none where it gives a piece, and to a requester of its own alone
TEST(node_speaks_of_three_requests)
{
	const RequestId a{ 100, 3 }, b{ 101, 1 }, c{ 102, 5 }, e{ 103, 9 };
	OneNode o(block_layout(2, 1, 5, 1), 1, {}, false, { StoredLog{ { a, 1 }, {} }, StoredLog{ { b, 1 }, {} }, StoredLog{ { c, 1 }, {} } });
	const RequestId mine = o.node.request();
	CHECK(mine == b);	// (the smallest number)
	Datagram d;
	d.asking = true;
	const auto answer = [&](int from) {
		d.from = from;
		d.stamp = Stamp{ Life{ 1, (uint32_t)from + 10 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		o.net.sent.clear();
		o.node.input(o.t, Arrived{ from, encode(d, o.node.group) });
		for (const auto &[to, x] : o.net.sent)
			if (to == from && !x.requests.empty())
				return x.requests;
		return std::vector<RequestSaid>{};
	};
	const auto speaks = [](const std::vector<RequestSaid> &s, const RequestId &r) { return std::count_if(s.begin(), s.end(), [&](const RequestSaid &x) { return x.request == r; }); };
	const auto of = [](const std::vector<RequestSaid> &s, const RequestId &r) {	// what it says of r's requester
		const auto x = std::find_if(s.begin(), s.end(), [&](const RequestSaid &x) { return x.request.requester == r.requester; });
		return x != s.end() ? *x : RequestSaid{};
	};
	std::set<RequestId> in_turn;
	for (int k = 0; k < 2; k++) {
		const std::vector<RequestSaid> s = answer(3);
		CHECK(s.size() == 2 && speaks(s, mine) == 1 && s.front().tokens == 0);
		in_turn.insert(s.front().request);
	}
	CHECK(in_turn.size() == 2 && !in_turn.count(mine));
	const RequestId first = *in_turn.begin();
	CHECK(answer(2).front().request == first || answer(2).front().request == first);	// (its own turn with each)
	// node 3 spoke last of one this node knows nothing of; what it says of it is what is written
	d.requests = { RequestSaid{ e, 0 } };
	CHECK(of(answer(3), e) == (RequestSaid{ { e.requester, 0 } }));
	o.writes();
	CHECK(of(answer(3), e) == RequestSaid{ e });
	const auto ends = [&](uint32_t number) {	// node 4 says that e's requester is at this number
		Datagram over;
		over.from = 4;
		over.stamp = Stamp{ Life{ 1, 14 }, o.t += 1000000 };
		over.requests = { RequestSaid{ { e.requester, number } } };
		o.node.input(o.t, Arrived{ 4, encode(over, o.node.group) });
		o.writes();
	};
	const auto a_while = [&] {	// what was new was told
		for (int k = 0; k < 3; k++)
			o.node.input(o.t += o.node.times.poll, Due{});
	};
	// it ended here: who speaks of it hears so, whatever the turn is at
	ends(e.number + 1);
	a_while();
	d.section.request = first;
	CHECK(speaks(answer(3), first) == 1 && speaks(answer(3), first) == 1);
	d.section.request = {};
	std::vector<RequestSaid> s = answer(3);
	CHECK(s.size() == 3 && s.back() == ended(e));
	// new: the first of what it says to each at once, for a poll period; it is in no turn after
	ends(e.number + 2);
	o.node.input(o.t += o.node.tick_ns(), Due{});
	d.requests.clear();
	CHECK(answer(2).front().request.requester == e.requester && answer(3).front().request.requester == e.requester);
	a_while();
	for (int k = 0; k < 3; k++)
		CHECK(of(answer(2), e) == RequestSaid{});
	d.requests.clear();
	s = answer(a.requester);
	CHECK(s.size() == 1 && s.front().request == a);
}

// The tokens a header lacks are asked of a node that says it has more of them, of that one alone and as what no step waits
// for, so many at once. Once every token is in the storage the run is over and the request's logs go, though no one said
// it is done; what it has it says still and gives of its storage. Node 1, on the last stage: no step of its takes a token
TEST(node_makes_a_header_whole)
{
	const RequestId a{ 5, 1 };
	const int32_t L = 40;		// a prompt of one step
	OneNode o;
	o.begins(Request{ a, L, 8, { 11 } });
	o.piece(handed_name(a, 0, 0), handed(11, 'a'));
	o.writes();
	CHECK(o.node.run_no() == 1 && o.node.record().tokens == 0 && o.node.log({ a, 1 }));
	Datagram other;			// node 3, on its shard, has all but five
	other.from = 3;
	other.self.shard = 1;
	computes(other, a);
	other.section.rec.prompt = true;
	const auto says = [&](int32_t tokens, std::optional<Piece> piece = {}) {
		other.stamp = Stamp{ Life{ 1, 13 }, o.t += 1000000 };
		other.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		other.requests = { RequestSaid{ a, tokens } };
		o.net.sent.clear();
		o.node.input(o.t, Arrived{ other.from, encode(other, o.node.group) });
		if (piece)
			o.node.input(o.t, Arrived{ other.from, encode_piece(*piece, other.from, o.node.group) });
	};
	// the tokens asked for since, by whom they are asked of; each as of the class no step waits for
	const auto asked = [&] {
		std::set<int32_t> steps;
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &ask : d.asks)
				if (ask.name.kind == Kind::token) {
					CHECK(to == other.from && ask.of == Class::bulk);
					steps.insert(ask.name.step);
				}
		return steps;
	};
	const auto token = [&](int32_t i) {
		std::vector<char> b;
		put_int(b, 100 + i);
		return piece_at(token_name(a, i), b, 0);
	};
	says(L - 5);
	CHECK(asked().size() == (size_t)header_names_at_once && *asked().rbegin() == header_names_at_once - 1);
	for (int32_t i = 0; i < L - 5; i++)
		says(L - 5, token(i));
	CHECK(o.node.record().tokens == L - 5 && o.node.run_no() == 1);
	says(L);
	CHECK(asked() == (std::set<int32_t>{ 35, 36, 37, 38, 39 }));
	// node 3 gives none; node 2 says again what it said before, and is asked
	other.from = 2;
	says(L);
	CHECK(asked().empty());
	o.t += ms_ns(o.set.ask_again_ms);
	says(L);
	CHECK(asked() == (std::set<int32_t>{ 35, 36, 37, 38, 39 }));
	for (int32_t i = L - 5; i < L; i++)
		says(L, token(i));
	CHECK(o.node.record().tokens == L && o.node.run_no() == 1 && o.storage.logs_dropped.empty());
	o.writes();
	CHECK(!o.node.request() && o.node.requests().computed(a) && o.node.run_no() == 0 && o.compute.forgotten == std::vector<uint32_t>{ 1 });
	CHECK(o.storage.logs_dropped == std::vector<LogId>{ LogId({ a, 1 }) } && !o.node.log({ a, 1 }));
	CHECK(o.node.requests().tokens(a) == L && o.node.record() == LaneRecord{});
	// asked for one, it reads it of its storage and gives it
	other.asks = { Ask{ token_name(a, 7), 0, 0 } };
	says(0);
	CHECK(o.storage.header_reads.back() == token_name(a, 7));
	o.net.sent.clear();
	o.node.input(o.t, Stored::log_read(header_log(a), token_name(a, 7), true, token(7).bytes));
	CHECK(std::any_of(o.net.sent.begin(), o.net.sent.end(), [&](const auto &x) { return x.first == 2 && x.second.piece && x.second.piece->name == token_name(a, 7); }));
}

// A requester's request says that those before it ended: the lane that is on one of them is done with it, whoever says so
// or not, and nothing is kept of it. So does its word that it took every token
TEST(node_hears_a_requester_say_what_ended)
{
	const RequestId a{ 5, 1 }, next{ 5, 2 };
	for (const bool all : { true, false }) {
		OneNode o;
		o.begins(Request{ a, 4, 8, { 11 } });
		o.piece(handed_name(a, 0, 0), handed(11, 'a'));
		o.writes();
		CHECK(o.node.run_no() == 1);
		Datagram d;
		d.from = 5;
		d.stamp = Stamp{ Life{ 1, 15 }, o.t += 1000000 };
		d.section.request = all ? a : next;
		d.requests = { all ? ended(a) : RequestSaid{ next, 0 } };
		o.node.input(o.t, Arrived{ 5, encode(d, o.node.group) });
		CHECK(!o.node.request() && o.node.requests().ended(a) && o.node.run_no() == 0 && o.node.held_bytes() == 0);
		CHECK(o.storage.headers_dropped == std::vector<RequestId>{ a } && o.storage.logs_dropped == std::vector<LogId>{ LogId({ a, 1 }) } && !o.node.log({ a, 1 }));
		// said again by one that has not heard: it stays ended
		o.hears();
		CHECK(o.node.requests().ended(a) && o.node.run_no() == 0);
	}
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
	auto held = [&](const Layout &lay, const Settings &x) { return Node::held_most(lay, terms_of(x, {}), timing_of(x), x.chunk_len, b); };
	auto values = [&](const Layout &lay, const Settings &x) { return held(lay, x).values; };
	auto serves = [&](const Settings &x) { return held(l, x).serving; };
	auto tables = [&](const Layout &lay, const Settings &x) { return held(lay, x).tables; };
	const RequestValues v = values(l, s);
	CHECK(v.kept_layer == steps * (8 * 100 + 2 * value_held) && v.kept_ple == steps * (8 * 10 + value_held));
	CHECK(v.kept == steps * (8 * (2 * 200 + 2 * 300) + 4 + 6 * value_held));
	CHECK(v.flight_layer == 8 * 100 + 2 * value_held && v.flight_ple == 8 * 10 + value_held);
	// the stage before's two parts of its handoff outweigh the other shard's part of an all-reduce; of each value that
	// comes, a parity kept: a piece's bytes
	CHECK(v.flight == 2 * 8 * 300 + 2 * 8 * 50 + 3 * 2 * (value_held + piece_bytes) + 2 * 4 * 8 + 2 * (value_held + piece_bytes));
	CHECK(v.of_stage(10, true) == 10 * (v.kept_layer + v.flight_layer) + v.kept_ple + v.flight_ple + v.kept + v.flight &&
	      v.of_stage(10, false) == v.of_stage(10, true) - v.kept_ple - v.flight_ple);
	// the request it computes and a token a position, as it came and as it is read, and a place a requester it hears
	Settings longer = s;
	longer.n_ctx = 2 * s.n_ctx;
	CHECK(tables(l, longer) - tables(l, s) == (uint64_t)s.n_ctx * (2 * 4 + Headers::token_held));
	CHECK(Headers::held_most(s.n_ctx, 3) == (uint64_t)s.n_ctx * (2 * 4 + Headers::token_held) + 3 * Headers::place_held);
	// one step whole, as its log has it
	const RequestValues step = step_values(l, 8, b);
	CHECK(steps * step.kept == v.kept && steps * step.kept_layer == v.kept_layer && step.flight == 0);
	// a link down that takes more givers at once fills its log with as many more steps; one shard a stage: no other
	// shard's parts, no handoff
	Settings more = s;
	more.down_mbit = 200;
	CHECK(values(l, more).kept == (steps + 5) * step.kept && values(l, more).flight == v.flight);
	const RequestValues one = values(block_layout(2, 1, 4, 1), s);
	CHECK(one.flight == 2 * 2 * 8 + 2 * (value_held + piece_bytes) && one.kept == steps * (8 * 2 * 200 + 4 + 6 * value_held));
	// what it reads of its storage for others: six ranges of the weights (three of a first copy, three of one more); of its
	// logs, as many bytes as three for what a step waits for, and as three for what a log is filled with
	const uint64_t reads = 12 * (512 * 1024 + value_held);
	CHECK(Holdings::read_most(terms_of(s, {})) == reads);
	// what it serves: that, the outbox's windows (its stage's others and the next stage's, a puller)
	const uint64_t serving = serves(s);
	CHECK(serving > reads + 9 * 64 * 1024);
	Settings wide = s;
	wide.up_mbit = 40;	// twice the link up: twice the window
	CHECK(serves(wide) > serving + 5 * 64 * 1024);
	// what it pulls: two ranges of each of five givers on their way (a link down five times the link up) and one more
	// waiting to be written while one is (Residence::unwritten_most); a link down ten times the link up, ten more
	CHECK(held(l, s).pulled == 11 * (512 * 1024 + value_held));
	Settings wider = s;
	wider.down_mbit = 200;
	CHECK(held(l, wider).pulled == 21 * (512 * 1024 + value_held));
	// ... and which of them are written, a bit a range of the largest whole: a stage's tables of 3 GiB, 6144 ranges
	ModelShape big(1);
	big.stages[0].tables_bytes = 3ull << 30;
	CHECK(Residence::held_most(terms_of(s, big)) == 11 * (512 * 1024 + value_held) + 6144 / 8);
	// its tables: with the nodes, and with its link up (the pieces it gave in a timeout)
	CHECK(tables(block_layout(2, 2, 16, 1), s) > tables(l, s));
	Settings fast = s;
	fast.up_mbit = 100;
	CHECK(tables(l, fast) > tables(l, s));
	// of each node, what the placement tables keep: each says its own
	CHECK(Placement::node_held == 3 * 48 + 5 * 4 + 2 * 24 + 2 * 28);
}

// A requester comes to a node, whichever: node 1 of five. It asks the requester for the request itself and computes it; it says
// what it has of it as its storage has written it, and that it ended the same; and, once it has heard another node, the
// number past every one it knows of
TEST(node_takes_a_request_in)
{
	OneNode o;
	const Request q{ { 5, 1 }, 4, 8, { 11 } }, q2{ { 6, 1 }, 4, 8, { 22 } };
	const RequestId a = q.id, b = q2.id;
	const auto speaks = [&](const Request &r, bool all, bool gives) {	// its requester says that it wants it, or has all of it
		Datagram d;
		d.from = r.id.requester;
		d.stamp = Stamp{ Life{ 1, (uint32_t)d.from + 10 }, o.t += 1000000 };
		d.section.request = r.id;
		d.requests = { all ? ended(r.id) : RequestSaid{ r.id, 0 } };
		d.asking = true;
		o.net.sent.clear();
		o.node.input(o.t, Arrived{ d.from, encode(d, o.node.group) });
		if (gives)	// (the request itself, alone in its datagram as any piece)
			o.node.input(o.t, Arrived{ d.from, encode_piece(piece_at(request_name(r.id), encode_request(r), 0), d.from, o.node.group) });
		o.reads_headers();
	};
	const auto says = [&](int x, const std::vector<RequestSaid> &requests, uint32_t next) {	// another node, of the requests
		Datagram d;
		d.from = x;
		d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000000 };
		d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
		d.self.shard = x % 2;
		d.requests = requests;
		d.next = next;
		o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
		o.reads_headers();
	};
	using Word = std::pair<RequestSaid, uint32_t>;
	const auto told = [&](int requester) {	// what it was said last: of its own, and the number past those there are
		std::optional<Word> out;
		for (const auto &[to, d] : o.net.sent)
			if (to == requester && !d.requests.empty())
				out = { d.requests.front(), d.next };
		return out;
	};
	speaks(q, false, false);
	CHECK(o.net.asked(5, request_name(a)) && told(5) == Word(RequestSaid{ { 5, 0 } }, 0));	// (nor does it know of the numbers)
	o.writes();
	speaks(q, false, true);
	CHECK(o.node.request() == a && told(5) == Word(RequestSaid{ a }, 0));	// (not written yet)
	o.writes();
	says(3, {}, 7);
	speaks(q, false, false);
	CHECK(told(5) == Word(RequestSaid{ a, 0 }, 7));
	// another requester's of the same number is behind it
	speaks(q2, false, false);
	speaks(q2, false, true);
	CHECK(o.node.requests().queued().size() == 2 && o.node.request() == a);
	// the requester has every token
	speaks(q, true, false);
	CHECK(o.node.requests().ended(a) && o.node.request() == b && told(5) == Word(RequestSaid{ a }, 7));
	o.writes();
	speaks(q, true, false);
	CHECK(told(5) == Word(ended(a), 7));
	says(3, { RequestSaid{ a, 0 } }, 2);
	CHECK(o.node.requests().ended(a) && o.node.request() == b);
}

// A node's entry in the roster is what it says of itself: none while it is as the layout has it; gone to another shard,
// one that says so, told to whoever answers it. It meets every other node in its turn, a poll period each: those of the
// other stage too, which nothing else has it ask. And an entry of itself that another keeps, of a life not earlier than
// its own: its storage was wiped, and it takes the incarnation after. Node 3 of five, on shard 1 with node 1, which
// answers it is on it before the node goes
TEST(node_keeps_its_entry_and_meets_the_others)
{
	OneNode o(block_layout(2, 1, 5, 1), 3);
	const auto hears = [&](bool asking) {	// the last node, which heard the node's last datagram to it
		if (auto it = o.net.last.find(o.last); it != o.net.last.end())
			o.said.echo = it->second;
		o.said.asking = asking;
		o.hears();
	};
	hears(true);
	CHECK(!o.node.roster().listed() && o.node.roster().digest() == 0 && o.net.sent.back().first == o.last && o.net.sent.back().second.roster == 0);
	std::set<int> asked;
	for (int k = 0; k < 5 * 40; k++) {	// five poll periods of ticks, the last node heard in each
		o.net.sent.clear();
		o.node.input(o.t += o.node.tick_ns(), Due{});
		for (const auto &[to, d] : o.net.sent)
			if (d.asking && d.asks.empty())
				asked.insert(to);
		if (k % 40 == 0)
			hears(false);
	}
	CHECK(asked.count(0) && asked.count(1) && asked.count(2) && !asked.count(3));
	// it goes to shard 0, left with no node: its entry says so, and is told to the last node
	o.answers(1, 1);
	o.net.sent.clear();
	o.lose({ 0, 2 });
	CHECK(o.node.shard() == 1 && o.net.asked_about_itself(1));	// (what node 1 said before is no word to leave on: it is asked)
	o.answers(1, 1);
	const Listing *own = o.node.roster().entry(3);
	CHECK(o.node.shard() == 0 && o.node.roster().listed() && own && own->shard == 0 && own->seq == 1 && own->life == (Life{ 1, 1 }));
	CHECK(std::any_of(o.net.sent.begin(), o.net.sent.end(), [&](const auto &s) {
		return s.first == o.last && std::find(s.second.entries.begin(), s.second.entries.end(), *own) != s.second.entries.end();
	}));
	hears(true);
	CHECK(o.net.sent.back().first == o.last && o.net.sent.back().second.roster == o.node.roster().digest());
	// the last node keeps an entry of the node of incarnation 5: the node's storage was wiped since
	o.said.entries = { Listing{ 3, Life{ 5, 9 }, 3, 1, {}, {} } };
	hears(false);
	CHECK(o.node.evidence().life == (Life{ 6, 1 }) && o.node.roster().entry(3)->life == (Life{ 6, 1 }) && o.node.roster().entry(3)->shard == 0);
}

namespace {
// node x, of shard q, says it is there and answers; with r: it computes r, its log as far as `to`
void word_of(OneNode &o, int x, int32_t q, const std::vector<Answer> &as, const RequestId *r = nullptr, int32_t to = NONE, bool loaded = true)
{
	Datagram d;
	d.from = x;
	d.stamp = Stamp{ Life{ 1, (uint32_t)x + 10 }, o.t += 1000 };
	d.echo = Stamp{ o.node.evidence().life, o.t - 1 };
	d.self.shard = q;
	d.self.loaded = loaded;
	d.answers = as;
	if (r) {
		computes(d, *r);
		d.section.rec.prompt = true;
		d.section.rec.cache = to;
		d.section.rec.log_to = LogTo{ to, to };
	}
	o.node.input(o.t, Arrived{ x, encode(d, o.node.group) });
}
}

// Nodes that hold the slots and give nothing do not keep the others out. Seven say they hold the shard, and each asked
// says as much waits before the range as ever. The ranges go from one to the next of the five that have slots, and
// then wait for a slot before the sixth, asked of no one: so the five are asked no more, their slots are free in the
// time an ask lasts, and the sixth and the seventh are asked. At no time were more than five asked within that time
TEST(node_asks_on_past_the_nodes_that_hold_its_slots_and_give_nothing)
{
	OneNode o(block_layout(2, 1, 17, 1), 0, {}, true, {}, 24 * Terms{}.range_bytes);
	o.hears();
	const std::vector<int> there{ 2, 4, 6, 8, 10, 12, 14 };
	for (int x : there)
		word_of(o, x, 0, {});
	const uint64_t t0 = o.t, void_after = o.node.times.slot_void(o.node.terms.link);
	const int most = Link{}.givers_at_once();
	std::map<int, uint64_t> first, last, heard;
	int at_once = 0;
	while (o.t < t0 + ms_ns(6000)) {
		o.net.sent.clear();
		o.node.input(o.t += o.node.tick_ns(), Due{});
		std::map<int, std::vector<Answer>> say;
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &k : d.asks)
				if (k.name.kind == Kind::weights) {
					CHECK(k.ready);	// (of what it holds: the ask is left with none)
					first.try_emplace(to, o.t - t0);
					last[to] = o.t;
					say[to].push_back(Answer{ k.name, true, 100000 });
				}
		at_once = std::max(at_once, (int)std::count_if(last.begin(), last.end(), [&](const auto &l) { return o.t - l.second < void_after; }));
		CHECK(o.node.slots_taken() <= most);
		for (int x : there)
			if (say.count(x) || o.t - heard[x] > ms_ns(500))
				word_of(o, x, 0, say[x]), heard[x] = o.t;
	}
	uint64_t latest = 0;
	for (const auto &[x, at] : first)
		latest = std::max(latest, at);
	CHECK(first.size() == there.size() && latest < ms_ns(3000) && at_once == most, std::format("{} asked, the last first after {} ms; {} at once", first.size(), latest / 1000000, at_once));
}

// A log's values are not kept waiting by one more copy. The node pulls another stage's shard, of nodes that hold all
// five slots, when a request comes whose log it is to fill, of a node that is none of the five. The log's values wait
// for a slot, and press as if they were asked: no new range is begun. Whether the five give their ranges, which then come and are asked no more, or say they hold them and give
// nothing, so that the ranges go from one to the next and then wait for a slot themselves: the slots are free an ask's
// time after, and the log is asked for, of the node that has it and of no other
TEST(node_fills_its_log_before_one_more_copy)
{
	for (const bool gives : { true, false }) {
		Settings set;
		set.range_kb = 1;
		OneNode o(block_layout(2, 3, 73, 2), 3, set, false, {}, 2000 * 1024);
		const RequestId a{ 73, 1 };
		CHECK(o.layout.stores[3] == (std::set<int>{ 2, 3 }) && o.layout.stage(3) == 1 && o.layout.stage(4) == 1 && o.layout.stage(2) == 0);
		const std::vector<int> other{ 2, 8, 14, 20, 26, 32, 38, 44, 50, 56, 62, 68 };
		std::map<int, uint64_t> heard;
		o.hears();
		for (int x : other)
			word_of(o, x, 2, {});
		const uint64_t t0 = o.t;
		uint64_t log_first = 0, began = 0;
		// (it presses from the settle after the one that finds it waiting: two ranges of each giver may begin meanwhile)
		const int most_at_once = Link{}.givers_at_once() * 2;
		int anew = 0;
		std::set<Name> seen;
		std::set<int> log_of;
		size_t w = 0;
		while (o.t < t0 + ms_ns(4000)) {
			if (!began && o.t > t0 + ms_ns(1000)) {
				o.begins(Request{ a, 12, 40, { 11 } });
				word_of(o, 4, 4, {}, &a, 9);
				began = o.t;
			}
			o.net.sent.clear();
			o.node.input(o.t += o.node.tick_ns(), Due{});
			const auto sent = o.net.sent;
			std::map<int, std::vector<Answer>> say;
			for (const auto &[to, d] : sent)
				for (const Ask &k : d.asks) {
					if (k.name.kind == Kind::weights && std::count(other.begin(), other.end(), to)) {
						if (began && !log_first && seen.insert(k.name).second)
							anew++;
						else
							seen.insert(k.name);
						const std::vector<char> bytes(1024, 'w');
						if (gives)
							for (uint32_t off : { 0u, piece_bytes })
								o.node.input(o.t += 1000, Arrived{ to, encode_piece(piece_at(k.name, bytes, off), to, o.node.group) });
						else	// (it holds it, and as much waits before it as ever)
							say[to].push_back(Answer{ k.name, true, 100000 });
					}
					if (k.name.kind == Kind::handed && k.name.step >= 2) {	// (past what its own next steps take)
						CHECK(k.ready);
						log_of.insert(to);
						if (!log_first)
							log_first = o.t;
					}
				}
			for (; w < o.storage.written.size(); w++)
				o.node.input(o.t, Stored::range_written(o.storage.written[w]));
			for (int x : other)
				if (say.count(x) || o.t - heard[x] > ms_ns(500))
					word_of(o, x, 2, say[x]), heard[x] = o.t;
			if (began)
				word_of(o, 4, 4, {}, &a, 9);
		}
		CHECK(log_first != 0 && log_first - began < ms_ns(gives ? 600 : 1500) && anew <= 2 * most_at_once && log_of == (std::set<int>{ 4 }),
		      std::format("{}: the log first asked {} ms after the request, of {} nodes; {} ranges begun meanwhile", gives ? "given" : "not given",
				  log_first ? (log_first - began) / 1000000 : 0, log_of.size(), anew));
	}
}

// A range that no node is known to hold is looked for by name of one node at a time. A value a step waits for, its ask
// with a node, is looked for meanwhile of the nodes of its shard and of the next by name: a range is not, for those
// would give with no slot
TEST(node_looks_for_a_range_of_one_node_at_a_time)
{
	OneNode o(block_layout(2, 1, 17, 1), 0, {}, true, {}, 24 * Terms{}.range_bytes);
	o.hears();
	const std::vector<int> there{ 2, 4, 6, 8, 10, 12, 14 };
	for (int x : there)	// (on its shard, with nothing of it)
		word_of(o, x, 0, {}, nullptr, NONE, false);
	const uint64_t t0 = o.t;
	std::map<int, uint64_t> heard;
	std::set<int> asked;
	int asks = 0;
	while (o.t < t0 + ms_ns(3000)) {
		o.net.sent.clear();
		o.node.input(o.t += o.node.tick_ns(), Due{});
		std::map<Name, std::set<int>> of;
		std::map<int, std::vector<Answer>> say;
		for (const auto &[to, d] : o.net.sent)
			for (const Ask &k : d.asks)
				if (k.name.kind == Kind::weights) {
					of[k.name].insert(to);
					asked.insert(to);
					asks++;
					say[to].push_back(Answer{ k.name });	// (it has it not)
				}
		for (const auto &[n, xs] : of)
			CHECK(xs.size() == 1, std::format("{} asked of {} nodes at once", n.str(), xs.size()));
		for (int x : there)
			if (say.count(x) || o.t - heard[x] > ms_ns(500))
				word_of(o, x, 0, say[x], nullptr, NONE, false), heard[x] = o.t;
	}
	CHECK(asks > 0 && asked.size() > 1, std::format("{} asks of {} nodes", asks, asked.size()));
}
