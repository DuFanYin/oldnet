// Tests of a step of one shard as a node runs it (model/run/runner.h), on a made-up model small enough to be written
// here and computed in milliseconds.
#include <unistd.h>

#include <cstdlib>
#include <format>
#include <map>
#include <string>
#include <vector>

#include "device/shared_device.h"
#include "gguf.h"
#include "model/kv_cache.h"
#include "model/model.h"
#include "model/run/cpu_backend.h"
#include "tests/model/harness.h"

namespace {

// a model file of three layers, all Gated DeltaNets, its weights small and pseudo-random: gone with this
struct TinyModel {
	std::string path;
	static constexpr int E = 64, hc = 2, lr = 16, S = 32, Hk = 2, Hv = 4, experts = 4, vocab = 64;

	TinyModel()
	{
		char name[] = "/tmp/tiny-model-XXXXXX";
		const int fd = mkstemp(name);
		CHECK(fd >= 0);
		close(fd);
		path = name;
		gguf_context *g = gguf_init_empty();
		gguf_set_val_str(g, "general.architecture", "qwen4exp");
		const std::map<std::string, int> ints = { { "block_count", 3 }, { "embedding_length", E },
			{ "hyper_connection.count", hc }, { "hyper_connection.low_rank", lr },
			{ "attention.head_count", 2 }, { "attention.head_count_kv", 1 }, { "attention.key_length", 32 },
			{ "rope.dimension_count", 16 }, { "expert_count", experts }, { "expert_used_count", 2 },
			{ "expert_shared_feed_forward_length", 64 }, { "ssm.state_size", S }, { "ssm.group_count", Hk },
			{ "ssm.time_step_rank", Hv }, { "ssm.inner_size", S * Hv }, { "ssm.conv_kernel", 4 },
			{ "ple.ngram_size", 2 }, { "ple.heads_per_ngram", 1 },
			{ "embedding_length_per_layer_input", 32 }, { "ple.conv_kernel", 4 }, { "ple.eos_token_id", 0 },
			{ "attention.indexer.top_k", 4 }, { "attention.indexer.head_count", 1 },
			{ "attention.indexer.key_length", 32 } };
		for (const auto &[k, v] : ints)
			gguf_set_val_u32(g, ("qwen4exp." + k).c_str(), (uint32_t)v);
		gguf_set_val_f32(g, "qwen4exp.rope.freq_base", 10000);
		gguf_set_val_f32(g, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
		const std::map<std::string, std::vector<int32_t>> arrays = {
			{ "rope.dimension_sections", { 4, 2, 2, 0 } }, { "attention.recurrent_layers", { 1, 1, 1 } },
			{ "attention.compress_ratios", { 0, 0, 4 } }, { "ple.layer_multipliers", { 1, 1 } },
			{ "ple.head_offsets", { 0 } }, { "ple.head_vocab_sizes", { vocab } }
		};
		for (const auto &[k, v] : arrays)
			gguf_set_arr_data(g, ("qwen4exp." + k).c_str(), GGUF_TYPE_INT32, v.data(), v.size());
		ggml_context *ctx = ggml_init({ 16 << 20, nullptr, false });
		uint32_t x = 12345;
		auto add = [&](const std::string &n, std::vector<int64_t> ne) {
			ggml_tensor *t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int)ne.size(), ne.data());
			for (int64_t i = 0; i < ggml_nelements(t); i++) {
				x = x * 1664525u + 1013904223u;
				((float *)t->data)[i] = ((float)(x >> 8) / 16777216.0f - 0.4f) * 0.2f;
			}
			ggml_set_name(t, n.c_str());
			gguf_add_tensor(g, t);
		};
		add("token_embd.weight", { E, vocab });
		add("output.weight", { E, vocab });
		add("output_hc_norm.weight", { E * hc });
		add("output_hc_down.weight", { E * hc, lr });
		add("output_hc_up.weight", { lr, E * hc });
		for (int il = 0; il < 3; il++) {
			const std::string b = std::format("blk.{}.", il);
			for (const char *mix : { "attn", "ffn" }) {
				add(std::format("{}hc_{}_norm.weight", b, mix), { E * hc });
				add(std::format("{}hc_{}_down_inject.weight", b, mix), { E * hc, lr + hc });
				add(std::format("{}hc_{}_up.weight", b, mix), { lr, E * hc });
			}
			add(b + "attn_qkv_gate.weight", { E, 2 * S * Hk + 2 * S * Hv });
			add(b + "ssm_beta_alpha.weight", { E, 2 * Hv });
			add(b + "ssm_a", { Hv });
			add(b + "ssm_dt.bias", { Hv });
			add(b + "ssm_conv1d.weight", { 4, 2 * S * Hk + S * Hv });
			add(b + "ssm_norm.weight", { S });
			add(b + "ssm_out.weight", { S * Hv, E });
			add(b + "ffn_gate_inp.weight", { E, experts });
			for (const char *p : { "up", "gate", "down" }) {
				add(std::format("{}ffn_{}_exps.weight", b, p), { E, 64, experts });
				add(std::format("{}ffn_{}_shexp.weight", b, p), { E, 64 });
			}
			add(b + "ffn_gate_inp_shexp.weight", { E });
		}
		const bool written = gguf_write_to_file(g, path.c_str(), false);
		ggml_free(ctx);
		gguf_free(g);
		CHECK(written);
	}
	~TinyModel() { unlink(path.c_str()); }
	TinyModel(const TinyModel &) = delete;
	TinyModel &operator=(const TinyModel &) = delete;
};

// The other nodes of a shard's, there at once and giving nothing of their own; what the shard's step gives them, and,
// with the device's time charged, that each comes no sooner than the ops it is made of take the device
struct Others final : Communicator {
	std::vector<std::string> given;  // what left, in order
	std::vector<std::vector<float>> values;
	std::vector<OpTrace> ops;  // charged so far (CpuPad::trace)
	bool charged = false;
	uint64_t since = 0;  // the step has waited for nothing since then
	size_t before = 0;   // ... the ops charged by then

	void begin()
	{
		since = device_ns();
		before = ops.size();
	}
	void leaves(const std::string &what, const std::vector<float> &v)
	{
		const uint64_t took = device_ns() - since;
		uint64_t device = 0;
		for (size_t i = before; i < ops.size(); i++)
			device += ops[i].device;
		if (charged)
			CHECK(device > 0 && took >= device,
				std::format("{}: {:.3f} ms after its work began, {:.3f} ms of the device's", what,
					(double)took / 1e6, (double)device / 1e6));
		given.push_back(what);
		values.push_back(v);
	}
	bool sum(uint32_t, std::vector<float> &v, size_t) override
	{
		leaves("a partial sum", v);
		begin();
		return true;
	}
	void hand_on(const std::vector<float> &v) override { leaves("what the stage hands on", v); }
	void give(std::vector<float> &&v) override { leaves("the handoff's partial sum", v); }
	bool handed_sum(std::vector<float> &) override
	{
		begin();
		return true;
	}
};

}  // namespace

// Nothing leaves a node before its device has made it (Communicator): a step's partial sums, what its stage hands on
// and its partial sum of the handoff, given while the step goes on, its end's hidden state or head's input, the head's
// rows, and the work outside a step. Of a stage's first, a middle and the last layer; and the same numbers whether the
// device's time is charged or not
TEST(leaves_when_made)
{
	const TinyModel tiny;
	CpuBackend cpu(1);
	const std::vector<std::vector<std::string>> want = { { "a partial sum", "what the stage hands on",
								     "the handoff's partial sum", "the step's end",
								     "the head's rows" },
		{ "a partial sum", "what the stage hands on", "the handoff's partial sum", "the step's end",
			"the head's rows" },
		{ "a partial sum", "a partial sum", "the step's end", "the head's rows" } };
	for (int layer = 0; layer < 3; layer++) {
		Model m;
		CHECK(m.load(tiny.path, ShardSpec{ layer, layer, 0, TinyModel::vocab, 2, 0, {} }, true));
		std::vector<float> hidden((size_t)handed_floats(m.shard.shard_hparams, m.shard.P), 0.01f);
		const int32_t token = 7;
		// steps of one token, each followed by the head's rows on its input (a stand-in where the stage has
		// none)
		auto run = [&](Runner &r, Others &o, int steps) {
			KvCache kv;
			kv.init(m, cpu.be, 16);
			for (int i = 0; i < steps; i++) {
				StepInput in;
				in.tokens = &token;
				in.hidden = m.shard.has_embd ? nullptr : hidden.data();
				in.T = 1;
				in.again = true;
				StepOutput out;
				o.begin();
				r.step(kv, in, out, &o);
				o.leaves("the step's end", out.head_input.empty() ? out.hidden : out.head_input);
				std::vector<float> logits;
				o.begin();
				r.head(out.head_input.empty() ? hidden.data() : out.head_input.data(), 1, logits);
				o.leaves("the head's rows", logits);
			}
		};
		Others plain, timed;
		Runner host(m, cpu.be);
		run(host, plain, 3);

		Runner r(m, cpu.be);
		r.pad.dev = duo();
		r.pad.dev.ops =
			300;  // far slower than the host, whose own overheads an op of so small a model's are not
		SharedDevice shared(
			CoreCosts{}, r.pad.dev.storage);  // its storage, the tables' rows' of the first layer
		r.pad.shared = &shared;
		r.pad.calibrate(cpu.be, 1, m.hp.n_used);
		{
			std::vector<OpSamples> measured(1);
			Others none;
			r.pad.samples = &measured[0];
			run(r, none, 3);
			r.pad.samples = nullptr;
			CHECK(r.pad.use(OpSamples::least(measured, 1, r.pad.costs.over), 1).empty());
		}
		r.pad.trace = &timed.ops;
		timed.charged = true;
		run(r, timed, 3);
		CHECK(timed.values == plain.values && timed.given == plain.given);
		CHECK(std::vector<std::string>(timed.given.begin(),
			      timed.given.begin() + (long)want[(size_t)layer].size()) == want[(size_t)layer]);
		CHECK(timed.given.size() == 3 * want[(size_t)layer].size());

		const uint64_t t0 = device_ns();
		r.outside([] {
			retire(1000000);
			return (uint64_t)0;
		});
		CHECK(device_ns() - t0 >= (uint64_t)(r.pad.dev.sw * r.pad.op_costs.sw * 1e6));
	}
}
