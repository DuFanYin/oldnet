// Shared by the node's tests. OneNode runs one node by hand: its network, compute side and storage only record what the
// node asks of them.
//
// Most datagrams the node hears come from the last node of the layout, which says what `last_node_message` holds.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/base/formats.h"
#include "protocol/node/node.h"
#include "protocol/transport/pieces.h"
#include "tests/check.h"
#include "tests/protocol/null_storage.h"
#include "tests/protocol/times.h"

namespace node_tests {

using namespace protocol;
using Bytes = std::vector<char>;

// ---- what the node runs on: each records what the node did with it

// A datagram the node sent: one that says something, or (piece) a piece alone.
struct Sent : Datagram {
	int32_t to = -1;
	std::optional<Piece> piece;

	bool asks_for(const ValueName &name) const
	{
		return std::any_of(asks.begin(), asks.end(), [&](const Ask &ask) { return ask.name == name; });
	}
	// Not a parity.
	bool is_piece_of(const ValueName &name) const { return piece && piece->name == name && !piece->parity_count; }
};

struct NotedNetwork : NodeNetwork {
	uint32_t group_id = 0;  // the node's
	std::vector<Sent> sent;
	std::map<int, Stamp> last_stamps;  // by receiver: the stamp of the last datagram that was no piece

	void send(int32_t to, Bytes &&bytes) override
	{
		Sent datagram;
		if (std::optional<ReceivedPiece> received = decode_piece(bytes, group_id))
			datagram.piece = std::move(received->piece);
		else {
			static_cast<Datagram &>(datagram) = decode(bytes, group_id).value();
			last_stamps[to] = datagram.stamp;
		}
		datagram.to = to;
		sent.push_back(std::move(datagram));
	}

	std::set<int32_t> asked_of(const ValueName &name) const
	{
		std::set<int32_t> nodes;
		for (const Sent &datagram : sent)
			if (datagram.asks_for(name))
				nodes.insert(datagram.to);
		return nodes;
	}
	bool asked(int32_t node, const ValueName &name) const { return asked_of(name).count(node) > 0; }
	bool asked_any(const ValueName &name) const { return !asked_of(name).empty(); }
	// Whether it sent the node a datagram that wants an answer.
	bool asked_about_itself(int32_t node) const
	{
		return std::any_of(sent.begin(), sent.end(),
			[&](const Sent &datagram) { return datagram.to == node && datagram.wants_answer; });
	}
	std::vector<Answer> answers_to(int32_t node) const
	{
		std::vector<Answer> answers;
		for (const Sent &datagram : sent)
			if (datagram.to == node)
				answers.insert(answers.end(), datagram.answers.begin(), datagram.answers.end());
		return answers;
	}
	// How many pieces of the value it sent to this node, or to anyone. Parities are not counted.
	int count_pieces(int32_t node, const ValueName &name) const
	{
		return static_cast<int>(std::count_if(sent.begin(), sent.end(),
			[&](const Sent &datagram) { return datagram.to == node && datagram.is_piece_of(name); }));
	}
	int count_pieces(const ValueName &name) const
	{
		return static_cast<int>(std::count_if(
			sent.begin(), sent.end(), [&](const Sent &datagram) { return datagram.is_piece_of(name); }));
	}
	std::set<int32_t> receivers() const
	{
		std::set<int32_t> nodes;
		for (const Sent &datagram : sent)
			nodes.insert(datagram.to);
		return nodes;
	}
};

struct Compute : ComputeSide {
	uint32_t epoch = 0;  // of the last load asked for
	std::vector<StepJob> jobs;
	std::vector<int32_t> head_steps;                      // the steps whose head it asked for
	std::vector<uint32_t> ended_runs, dropped_kv_caches;  // runs that ended; runs whose KV cache was dropped

	void load_shard(int, uint32_t load_epoch) override { epoch = load_epoch; }
	void drop_load() override {}
	void compute_step(StepJob &&job) override { jobs.push_back(std::move(job)); }
	void compute_head(const RunId &, int32_t step, Bytes &&) override { head_steps.push_back(step); }
	void give_allreduce_input(uint32_t, uint32_t, int32_t, uint8_t, AllreduceInput &&) override {}
	void add_slices(uint32_t, uint32_t, int32_t, uint8_t, int, std::vector<std::vector<char>> &&) override {}
	void drop_kv_cache(uint32_t run_number) override { dropped_kv_caches.push_back(run_number); }
	void end_run(uint32_t run_number) override { ended_runs.push_back(run_number); }
	// The snapshots it was asked to save, each with its size, and to load, each with the ticket of its answer.
	std::vector<std::pair<ValueName, uint64_t>> saved_snapshots;
	std::vector<std::pair<ValueName, Ticket>> loaded_snapshots;
	void save_kv_cache(uint32_t, const ValueName &snapshot, uint64_t bytes) override
	{
		saved_snapshots.emplace_back(snapshot, bytes);
	}
	void load_kv_cache(const RunId &run, uint32_t kv_cache_version, const ValueName &snapshot) override
	{
		loaded_snapshots.emplace_back(snapshot,
			Ticket{ .load_epoch = epoch,
				.run_number = run.number,
				.kv_cache_version = kv_cache_version,
				.step = snapshot.step });
	}
};

// A value written to a log or read from one.
struct LogValue {
	LogId log;
	ValueName name;
	bool operator==(const LogValue &) const = default;
};
using LogValues = std::vector<LogValue>;

struct Storage : tests::NullStorage {
	// what it held when the process started
	std::vector<StoredLog> found_logs;
	std::vector<RequestMark> found_marks;
	std::vector<StoredLog> stored_logs() const override { return found_logs; }
	std::vector<RequestMark> stored_marks() const override { return found_marks; }

	// Weights and tables: the ranges to read, the ranges to write, each as the storage answers it, the objects
	// stored whole since the start, and the table rows to read.
	std::vector<ValueName> range_reads, stored_objects;
	std::vector<RangeWritten> range_writes;
	std::vector<ValueName> row_reads;
	void read_range(const ValueName &range, uint64_t, size_t, Priority) override { range_reads.push_back(range); }
	void write_range(const ValueName &range, uint64_t, Bytes &&, uint64_t pull, Priority) override
	{
		range_writes.emplace_back(range, pull);
	}
	RangeWritten written(const ValueName &range) const { return tests::last_written(range_writes, range); }
	void record_object_stored(const ValueName &object) override { stored_objects.push_back(object); }
	std::vector<ValueName> dropped_objects;
	void drop_object(const ValueName &object) override { dropped_objects.push_back(object); }
	void read_table_rows(const ValueName &rows, int, std::vector<int32_t> &&, Priority) override
	{
		row_reads.push_back(rows);
	}

	// Logs: the values written and read, and the logs dropped. The same for the request headers, with the bytes
	// written. And the marks written.
	LogValues log_writes, log_reads;
	std::vector<LogId> logs_dropped;
	std::vector<ValueName> header_writes, header_reads;
	std::map<ValueName, Bytes> header_bytes;
	std::vector<RequestId> headers_dropped;
	std::vector<RequestMark> mark_writes;
	void append_log(const LogId &log, const ValueName &name, std::shared_ptr<const Bytes> bytes, Priority) override
	{
		if (is_header_log(log)) {
			header_writes.push_back(name);
			header_bytes[name] = *bytes;
		} else
			log_writes.push_back({ log, name });
	}
	void read_log(const LogId &log, const ValueName &name, Priority) override
	{
		if (is_header_log(log))
			header_reads.push_back(name);
		else
			log_reads.push_back({ log, name });
	}
	void drop_log(const LogId &log) override
	{
		if (is_header_log(log))
			headers_dropped.push_back(log.request);
		else
			logs_dropped.push_back(log);
	}
	void write_mark(const RequestMark &mark) override { mark_writes.push_back(mark); }

	int restarts = 0;  // how often it was told to wipe itself and restart the process
	void wipe_and_restart() override { restarts++; }
};

// ---- requests and values

// A prompt of one token, four tokens to generate, chunks of eight.
inline Request short_request(const RequestId &id, int32_t token = 11)
{
	return Request{ .id = id, .n_gen = 4, .chunk_len = 8, .prompt = { token } };
}

// A report that a request ended: it gives its requester's next number, and says that no such request exists.
inline RequestReport ended_report(const RequestId &id) { return { .request = { id.requester, id.number + 1 } }; }

// Stage 0's output of a step of one token: the number of tokens, the token, then the hidden state.
inline Bytes stage_output_bytes(int32_t token, char fill)
{
	Bytes bytes(12, fill);
	const int32_t tokens = 1;
	memcpy(bytes.data(), &tokens, 4);
	memcpy(bytes.data() + 4, &token, 4);
	return bytes;
}

// The inputs of a step that are the same on every shard of the last stage, with two stages of two shards: stage 0's
// output, the sum of its handoff, the head's sum. shared_input_bytes gives the bytes of one of them.
inline std::vector<ValueName> shared_inputs(const RequestId &request, int32_t step)
{
	return {
		stage_output_name(request, 0, step),
		sum_name(request, 0, handoff_allreduce, step),
		sum_name(request, 1, head_allreduce, step),
	};
}
inline Bytes shared_input_bytes(const ValueName &name)
{
	return name.kind == ValueKind::stage_output ? stage_output_bytes(11 + name.step, 'a') : Bytes(4, 's');
}

// ---- what another node says

// Answers for a value that a node was asked for: it holds the value, with `bytes_ahead` bytes queued before it; or it
// does not, and keeps the ask.
inline Answer held_answer(const ValueName &name, uint32_t bytes_ahead = 0)
{
	return { .name = name, .kind = Answer::Kind::sending, .bytes_ahead = bytes_ahead };
}
inline Answer kept_answer(const ValueName &name) { return { .name = name, .kind = Answer::Kind::ask_kept }; }

// How far a node is with the request it computes, as its lane record says.
inline LaneRecord begun_record() { return { .kv_cache_step = before_first_step, .has_request = true }; }
inline LaneRecord record_at_step(int32_t step)
{
	return { .kv_cache_step = before_first_step, .computing_step = step, .has_request = true };
}
// ... past a step: its KV cache includes the step, and its log has the shared values of the step
inline LaneRecord record_past_step(int32_t step)
{
	return { .kv_cache_step = step, .has_request = true, .log_progress = { .shared_through = step } };
}
// ... and its log also has its own shard's partial sums
inline LaneRecord record_logged_through(int32_t step)
{
	return { .kv_cache_step = step,
		.has_request = true,
		.log_progress = { .shared_through = step, .partial_sums_through = step } };
}

// What a node says in one datagram. A test sets only the fields it is about.
struct NodeMessage {
	int32_t node;
	int32_t shard = no_shard;
	bool is_loaded = true;
	std::optional<RequestId> computed_request = {};  // it reports this request, unless `request_reports` has others
	LaneRecord record = {};
	std::vector<RequestReport> request_reports = {};
	uint32_t lowest_free_request_number = 0;
	std::vector<Ask> asks = {};
	std::vector<Answer> answers = {};
	bool wants_answer = false;
	// None: its first incarnation, the same in every message of it.
	std::optional<Incarnation> incarnation = {};
	std::optional<Stamp> echo = {};  // none: it has just heard the node
};

// Makes the datagram say that its sender computes the request.
inline void set_computed_request(Datagram &datagram, const RequestId &request)
{
	datagram.lane.request = request;
	datagram.request_reports = { RequestReport{ .request = request, .held_token_count = 0 } };
	datagram.lowest_free_request_number = std::max(datagram.lowest_free_request_number, request.number + 1);
}

// ---- the node

struct NodeOptions {
	Layout layout = make_block_layout(2, 1, 5, 1);  // two stages of one shard, five nodes, requesters from 5 on
	int32_t id = 1;
	Settings settings = {};
	// true: its storage holds nothing when it starts. false: its home shard's weights, already loaded, and the
	// tables that the layout assigns to it.
	bool is_storage_empty = false;
	// the logs its storage holds, with the headers of their requests, each of four tokens
	std::vector<StoredLog> logs = {};
	uint64_t shard_bytes = 1;  // the weights of a shard
	// how many all-reduces of its own stage a step waits at, with eight bytes added up in each
	int own_allreduces = 0;
};

// The model's shape on the layout. A step waits at the all-reduces of the handoff and of the head, whose partial sums
// have no bytes a token, and at own_allreduces more. A stage's tables take one byte, and a snapshot eight whatever its
// positions.
inline ModelShape make_shape(const NodeOptions &options)
{
	ModelShape shape(options.layout.G);
	for (int32_t stage = 0; stage < options.layout.G; stage++) {
		ModelShape::StageShape &stage_shape = shape.stages[stage];
		stage_shape.weights_bytes = options.shard_bytes;
		stage_shape.tables_bytes = options.layout.reads_tables(stage) ? 1 : 0;
		stage_shape.snapshot_bytes = 8;
		stage_shape.allreduces.assign(options.own_allreduces, AllreduceBytes{ .own = 0, .added = 8 });
	}
	return shape;
}

struct OneNode {
	const Layout layout;
	const int last_node;  // the node that speaks to it
	Settings settings;
	NotedNetwork network;
	Compute compute;
	Storage storage;
	Node node;
	const Lane &lane = node.lane();
	uint64_t now = 1000000;
	Datagram last_node_message;  // what the last node says

	explicit OneNode(const NodeOptions &options = {})
		: layout(options.layout),
		  last_node(options.layout.N - 1),
		  settings(with_verify(options.settings)),
		  node(layout, make_shape(options), settings, options.id, network, compute, storage)
	{
		network.group_id = node.env.group_id;
		storage.found_logs = options.logs;
		for (const StoredLog &log : options.logs)
			add_found_header(log.id.request);
		const Incarnation incarnation{ .number = 1, .nonce = 1 };
		if (options.is_storage_empty)
			node.start(at(now), incarnation, {}, {});
		else {
			node.start(at(now), incarnation, { layout.home_shard(options.id) },
				layout.assigned_tables(options.id));
			finish_load();
		}
		last_node_message.sender = last_node;
		last_node_message.lane.record.has_request = true;
	}

	// ---- time goes on
	uint64_t retry_interval() const { return node.env.retry_interval().ns(); }  // an answer has come by then
	void advance(uint64_t ns) { node.input(at(now += ns), WakeupInput::tick); }
	void tick() { advance(node.tick_interval().ns()); }
	// What it sends that long after now, and nothing from before.
	const std::vector<Sent> &sent_after(uint64_t ns)
	{
		network.sent.clear();
		advance(ns);
		return network.sent;
	}
	// One gossip interval later. The node then looks who is with it on its shard, and for vacant shards.
	void advance_gossip_interval() { advance(node.env.timing.gossip_interval.ns()); }

	// ---- what the last node says and gives
	void hear_last_node()
	{
		send_last_node_message();
		finish_header_reads();
	}
	void receive_value(const Piece &piece)  // after what it says, in a datagram of its own
	{
		send_last_node_message();
		receive_piece(last_node, piece);
		finish_header_reads();
	}
	void receive_value(const ValueName &name, const Bytes &bytes) { receive_value(make_piece(name, bytes, 0)); }
	// The request itself comes and the mark that says so is written: from then on the node takes it as here.
	void receive_request(const Request &request)
	{
		receive_value(request_name(request.id), encode_request(request));
		finish_mark_writes();
		finish_header_reads();
	}
	void hear_asks(const std::vector<Ask> &asks)
	{
		last_node_message.asks = asks;
		hear_last_node();
		last_node_message.asks.clear();
	}
	// The last node computes the request and sends the request itself. The node computes it from here on, if it is
	// the first in order.
	void begin_request(const Request &request)
	{
		set_computed_request(last_node_message, request.id);
		hear_last_node();
		receive_request(request);
	}
	// The same if the node has the KV cache of a later request. It gives that up only after a failure timeout in
	// which no live node said that it has every token of this one.
	void switch_to_request(const Request &request)
	{
		begin_request(request);
		advance(node.env.timing.failure_timeout.ns());
		finish_header_reads();
	}

	// ---- what other nodes say
	void receive(const Datagram &datagram)
	{
		node.input(at(now),
			DatagramInput{ .sender = datagram.sender, .bytes = encode(datagram, node.env.group_id) });
	}
	void receive_piece(int32_t sender, const Piece &piece)
	{
		node.input(at(now),
			DatagramInput{ .sender = sender, .bytes = encode_piece(piece, sender, node.env.group_id) });
	}
	// The datagram of a message, sent that long after now.
	Datagram make_datagram(const NodeMessage &message, uint64_t after = common::ms_to_ns(1))
	{
		now += after;
		Datagram datagram;
		datagram.sender = message.node;
		const Incarnation first_incarnation{ .number = 1, .nonce = static_cast<uint32_t>(message.node) + 10 };
		datagram.stamp =
			Stamp{ .incarnation = message.incarnation.value_or(first_incarnation), .time = at(now) };
		datagram.echo = message.echo.value_or(
			Stamp{ .incarnation = node.membership().peer_records().incarnation(), .time = at(now - 1) });
		datagram.node_record.shard = message.shard;
		datagram.node_record.is_loaded = message.is_loaded;
		datagram.lowest_free_request_number = message.lowest_free_request_number;
		if (message.computed_request)
			set_computed_request(datagram, *message.computed_request);
		if (!message.request_reports.empty())
			datagram.request_reports = message.request_reports;
		datagram.lane.record = message.record;
		datagram.asks = message.asks;
		datagram.answers = message.answers;
		datagram.wants_answer = message.wants_answer;
		return datagram;
	}
	void hear(const NodeMessage &message, uint64_t after = common::ms_to_ns(1))
	{
		receive(make_datagram(message, after));
	}
	void hear_presence(int32_t sender, int32_t shard)
	{
		hear({ .node = sender, .shard = shard, .is_loaded = false });
	}
	// These nodes fail. For a whole failure timeout the last node says at each tick that it does not know when they
	// were last alive, and that all others are. By its own roster entry the last node is on no shard.
	void fail_nodes(const std::set<int32_t> &nodes)
	{
		last_node_message.liveness_ages.assign(static_cast<size_t>(layout.N), 0);
		for (int failed_node : nodes)
			last_node_message.liveness_ages[static_cast<size_t>(failed_node)] = age_unknown;
		last_node_message.roster_entries = { RosterEntry{ .node = last_node,
			.incarnation = { 1, 4 },
			.version = 1,
			.shard = no_shard,
			.storage_diff = {},
			.former_shards = {} } };
		for (const uint64_t until =
				(at(now) + node.env.timing.failure_timeout + 2 * node.env.timing.gossip_interval).ns();
			now < until;) {
			tick();
			last_node_message.echo = Stamp{ node.membership().peer_records().incarnation(), at(now) };
			hear_last_node();
		}
		last_node_message.liveness_ages.clear();
		last_node_message.roster_entries.clear();
		last_node_message.echo = Stamp{};
	}

	// how many nodes hold a provider slot
	int slots_taken() const { return node.fetcher().slots().taken_count(at(now)); }

	// ---- what its compute side answers, about the step it was asked for last
	Ticket ticket() const
	{
		const StepJob &job = compute.jobs.back();
		return Ticket{ .load_epoch = compute.epoch,
			.run_number = job.run.number,
			.kv_cache_version = job.kv_cache_version,
			.step = job.step };
	}
	void finish_load() { node.input(at(now), ShardLoaded(compute.epoch, true)); }
	void finish_stage_output(Bytes &&hidden_state = Bytes(4, 'h'))
	{
		node.input(at(now), StageOutputComputed(ticket(), std::move(hidden_state)));
	}
	// its best of the head's rows
	void finish_head_partial_sum()
	{
		node.input(at(now), PartialSumComputed(ticket(), head_allreduce, Bytes(8, 'm')));
	}
	void finish_step(std::optional<int32_t> token = {})
	{
		node.input(at(now), StepDone(ticket(), StepResult{ token.has_value(), token.value_or(no_token) }));
	}
	void compute_step(std::optional<int32_t> token = {})  // its stage output is produced, and the step is done
	{
		finish_stage_output();
		finish_step(token);
	}
	// A partial sum of the head's all-reduce, produced for others: it belongs to no KV cache.
	void finish_on_demand_head(int32_t step, char fill = 'm')
	{
		node.input(at(now),
			HeadPartialSumComputed(
				Ticket{ .load_epoch = compute.epoch, .run_number = 1, .step = step }, Bytes(8, fill)));
	}

	// ---- what its storage answers
	// All that was put to its headers and its logs so far is written.
	void finish_writes()
	{
		for (; headers_written < storage.header_writes.size(); headers_written++) {
			const ValueName name = storage.header_writes[headers_written];
			node.input(at(now), LogWritten(header_log_id(name.request), name));
		}
		finish_mark_writes();
		finish_log_writes(storage.log_writes.size());
	}
	// Of the marks alone. With the mark of a request itself written, the node takes the request as here.
	void finish_mark_writes()
	{
		for (; marks_written < storage.mark_writes.size(); marks_written++)
			node.input(at(now), MarkWritten(storage.mark_writes[marks_written]));
	}
	void finish_log_writes(size_t until)  // of the logs alone: the first `until` values
	{
		for (; logs_written < until; logs_written++) {
			const LogValue value = storage.log_writes[logs_written];
			node.input(at(now), LogWritten(value.log, value.name));
		}
	}
	// Answers the reads of headers that it holds.
	void finish_header_reads()
	{
		for (; headers_read < storage.header_reads.size(); headers_read++) {
			const ValueName name = storage.header_reads[headers_read];
			if (const auto bytes = storage.header_bytes.find(name); bytes != storage.header_bytes.end())
				finish_log_read(header_log_id(name.request), name, bytes->second);
		}
	}
	void finish_log_read(const LogId &log, const ValueName &name, const Bytes &bytes)
	{
		node.input(at(now), LogRead(log, name, true, Bytes(bytes)));
	}
	void fail_log_read(const LogId &log, const ValueName &name)
	{
		node.input(at(now), LogRead(log, name, false, {}));
	}
	// A range of weights or tables, one byte, comes and is written to its storage.
	void receive_range(const ValueName &range)
	{
		receive_value(range, Bytes(1, 'w'));
		node.input(at(now), storage.written(range));
	}

	uint64_t unused_pieces() const { return node.counts().pieces_unused; }

private:
	size_t logs_written = 0, headers_written = 0, marks_written = 0, headers_read = 0;

	// In these tests the node compares every result it caches with the same result made anew.
	static Settings with_verify(Settings settings)
	{
		settings.verify = 1;
		return settings;
	}
	void add_found_header(const RequestId &request)
	{
		if (!storage.found_marks.empty() && storage.found_marks.back().request == request)
			return;
		storage.found_logs.push_back(
			StoredLog{ .id = header_log_id(request), .names = { request_name(request) } });
		storage.found_marks.push_back(RequestMark{ .request = request, .first_token_step = 0, .n_gen = 4 });
	}
	void send_last_node_message()
	{
		last_node_message.stamp = Stamp{ .incarnation = { 1, 4 }, .time = at(now += common::ms_to_ns(1)) };
		receive(last_node_message);
	}
};

}  // namespace node_tests
