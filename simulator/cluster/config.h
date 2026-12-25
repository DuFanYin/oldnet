// A run's configuration: the network, the device every node is, the made-up model it computes, the checks broken on
// purpose; and a request as one place computes it (the reference).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "device/network.h"
#include "device/spec.h"
#include "protocol/io/compute.h"
#include "protocol/io/network.h"
#include "protocol/io/storage.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"

namespace simulator {

// The network: the nodes' (device::NetworkSpec) but no loss unless given; and what only a simulation sets. A datagram
// larger than a packet goes in fragments of mtu - 20 bytes, lost when one is. Loss: `loss` of the packets a link up
// sends, each alone (burst_ms 0), or `loss` of the time, in stretches of burst_ms on average (Gilbert's model): what loses
// packets one after another is on the way (a queue full, a signal faded) and passes in its own time, however little
// the node sends meanwhile.
struct NetConfig : device::NetworkSpec {
	NetConfig() { loss = 0; }
	double burst_ms = 0;
	int mtu = 1500;
	double dup = 0;			// datagrams delivered twice, at random
	double late = 0;		// datagrams up to late_s later, at random
	double late_s = 5;
};

// The protocol's own work, in instructions, on average: what the runtime counts as it goes, which the simulation's time
// cannot hang on. An input that may change what a node knows has it look at all it has to do (Node::settle): a message
// that says something, a tick, the compute's or the storage's answer. It grows with the layout (what each step waits for,
// so with a stage's width). A piece of a snapshot or of a shard's weights comes in a datagram of its own that says
// nothing else (protocol/transport/datagram.h, encode_bulk): one taken in is its bytes put in their place (bulk_in), one
// given its bytes read, once more for the parity, and written out (bulk_out, in whatever input it goes), both alike on
// any layout. A layout's profile has its own, as simulate --protocol-cost counts them on it. Averages are all that is
// charged: --protocol-cost says how a kind's inputs spread
struct ProtocolWork {
	uint64_t message = 0, tick = 0, call = 0, bulk_in = 0, bulk_out = 0;
};

// The model a node computes: a step is its all-reduces and one stretch more; its values' sizes; a shard's load and
// bytes; the tables' rows; the process's memory; the protocol's work an input. The defaults are test constants for small layouts (which
// no real shard fits; the protocol's work as simulate --protocol-cost counts it on the suite's, 3 x 3 with two nodes a
// shard, a request of 40 tokens without a fault); a layout of the real model takes its profile (model-info
// --sim-profile, simulate --profile).
struct FakeModel {
	ProtocolWork work = { .message = 24400, .tick = 26400, .call = 215800, .bulk_in = 1800, .bulk_out = 10200 };
	int allreduces = 2;			// a step's, but the head's
	// a layout of the real model, by stage: the all-reduces a step waits at, each a token's own bytes and those added
	// (empty: allreduces a step, the last of a stage before the last handed on, of partial_bytes with own_bytes own)
	std::vector<std::vector<protocol::AllreduceBytes>> stage_allreduces;
	double step_ms = 260;			// a step of one token on a shard, but its rows of the head
	std::vector<double> stage_ms;		// ... by stage (empty: step_ms on each): in a layout's profile what its memory reads of
						// the weights, which a rule reckons,
	std::vector<double> stage_ops_ms;	// ... and what its ops take beyond that, by stage, as measured (empty: nothing)
	double token_ms = 13;			// each token more of a step (a prompt's)
	std::vector<double> stage_token_ms;	// ... by stage, as measured (empty: token_ms on each)
	size_t hidden_bytes = 32768;		// what a stage hands on, a token
	size_t handed_bytes = 32784;		// ... with a handoff, but the handoff's sum
	size_t partial_bytes = 8192;		// a partial sum, a token
	size_t own_bytes = 0;			// ... of it the node's own, which the sum takes as it is
	int vocab = 248320;
	size_t head_in_bytes = 8192;		// the head's input a token
	double head_ms = 12;			// a shard's rows of the head
	double cb_ms = 1;			// an answer reaches the protocol up to this long later, at random
	bool warm = true;			// the run starts with every home shard read
	double mem_base = 168, mem_tok_kb = 224, graph_mb = 1, kv_cache_kb = 6;	// a process's memory, MiB
	double kv_cache_mb = 0.4, kv_cache_attn_mb = 2.6, kv_cache_pos = 2048;	// a KV cache's bytes as carried: kv_cache_mb, and kv_cache_attn_mb each kv_cache_pos positions
	std::vector<size_t> checkpoint_bytes, checkpoint_position_bytes;	// ... by stage: whatever its positions, and those each adds (empty: the three above)
	bool tiny = false;			// 16 bytes
	double load_ms = 15000;			// a shard read from storage
	double shard_mb = 30;			// ... its weights as a storage holds them, pulled of the nodes that hold it
	double tables_mb = 30;			// the tables a stage reads, as a storage holds them, pulled alike
	int rows_embd = 1, rows_ple = 16;	// a token's rows of the tables, and their bytes
	double row_embd_bytes = 2176, row_ple_bytes = 72;
	int rows_history = 2;			// the tokens before a step's its PLE rows are of (the n-grams': ple_ngram - 1)
	double ms_of(int g, int T = 1) const	// a step of T tokens on stage g
	{
		auto of = [g](const std::vector<double> &by_stage, double each) { return g >= 0 && g < (int)by_stage.size() ? by_stage[(size_t)g] : each; };
		return of(stage_ms, step_ms) + of(stage_ops_ms, 0) + of(stage_token_ms, token_ms) * (T - 1);
	}
	// a step's rows of the tables, of T tokens (the simulation's stage 0 reads both): how many, and their bytes as stored
	uint64_t rows_of(int T) const { return (uint64_t)T * (uint64_t)(rows_embd + rows_ple); }
	uint64_t rows_bytes(int T) const { return (uint64_t)((double)T * (rows_embd * row_embd_bytes + rows_ple * row_ple_bytes)); }
};

// a compute side that misbehaves, as the protocol must bear
struct PlantedBugs {
	double forgotten_answer = 0;		// a step forgotten still calls back, at random, with changed data
};

struct SimulationConfig {
	device::DeviceSpec device = device::duo256m();	// its memory (0: not watched), storage, core
	FakeModel model;
	PlantedBugs bugs;
	uint64_t work_ns(uint64_t instructions) const { return device.core.of(instructions); }	// on the device's core
	// a message a node takes in that says something: the kernel's work on it and the protocol's (ProtocolWork)
	uint64_t message_in_ns() const { return device.core.in + work_ns(model.work.message); }
};

struct Reference {				// a request computed in one place
	std::vector<int32_t> prompt;
	int n_gen = 0;
	protocol::RequestSteps steps;
	std::vector<int32_t> tokens;
	std::vector<std::vector<uint64_t>> kv_cache_hash;	// by step, by shard: after it
	int32_t last() const { return steps.M() + n_gen - 2; }
};

enum class Power { up, stopped, off };

}	// namespace simulator
