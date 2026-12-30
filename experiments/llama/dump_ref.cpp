// dump-ref: reference outputs from llama.cpp for checking the engine layer by layer.
//
// Runs a prompt through llama.cpp on one machine with logits for every position, saves the
// named tensors of the prefill and of the first decode steps as raw f32 files, and decodes
// greedily, saving the tokens and the top 5 logits of every step.
//
// usage: dump-ref -m <model.gguf> -o <dir> [-p <prompt> | -f <prompt file>] [-n 64] [-t 16] [-c 2048]
//                 [--steps 2] [--from-step 0] [--names a,b,...]
//   -c: context size (llama.cpp's KV cache size, n_ctx); prompts longer than 512 tokens are
//       processed 512 at a time (n_ubatch)
//   --from-step k: save the tensors of steps k..steps only
//   decode with n_kv >= 512 splits the keys over the threads: a reference for nodes with one
//   thread is made with -t 1
//   names: tensor names or prefixes ending in '-' (default
//   hc_init,l_last-,ffn_out-,ffn_moe_probs-,result_norm,result_output)
//   --layers 2,3 (rising): also every tensor named "<name>-2" or "<name>-3"
//
// <dir>/tokens.txt: prompt tokens, then one line per generated token: id and the top 5 (id:logit)
// <dir>/step<k>/index.txt: name ne0 ne1 ne2 ne3, one per saved tensor; <dir>/step<k>/<name>.f32
#include <print>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <exception>
#include <format>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "common/arguments.h"
#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "experiments/arguments.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

namespace experiments {

// mkdir -p
static void make_dirs(const std::string &path)
{
	for (size_t i = 1; i <= path.size(); i++) {
		if (i == path.size() || path[i] == '/')
			mkdir(path.substr(0, i).c_str(), 0755);
	}
	struct stat st;
	if (stat(path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
		throw std::runtime_error(std::format("cannot create {}", path));
}

static FILE *open_file(const std::string &path, const char *mode)
{
	FILE *f = fopen(path.c_str(), mode);
	if (!f)
		throw std::system_error(errno, std::generic_category(), std::format("cannot open {}", path));
	return f;
}

namespace {
struct Dump {
	std::vector<std::string> names;
	std::vector<int> layers;  // also every tensor named "<anything>-<il>" for these layers
	std::string dir;          // current step's directory, empty: not dumping
	FILE *index = nullptr;
};
}  // namespace

static bool wanted(const Dump &d, const std::string &name)
{
	for (const auto &n : d.names) {
		if (n.back() == '-' ? name.starts_with(n) : name == n)
			return true;
	}
	return !name.contains(' ') &&
		std::ranges::any_of(d.layers, [&](int il) { return name.ends_with(std::format("-{}", il)); });
}

static bool on_tensor(ggml_tensor *t, bool ask, void *ud)
{
	Dump &d = *static_cast<Dump *>(ud);
	if (d.dir.empty() || !wanted(d, t->name))
		return false;
	if (ask)
		return true;
	if (!ggml_is_contiguous(t)) {
		std::println(stderr, "dump-ref: {} is not contiguous, skipped", t->name);
		return true;
	}
	const int64_t n = ggml_nelements(t);
	std::vector<float> f(static_cast<size_t>(n));
	if (t->type == GGML_TYPE_F32)
		ggml_backend_tensor_get(t, f.data(), 0, ggml_nbytes(t));
	else if (t->type == GGML_TYPE_F16) {
		std::vector<ggml_fp16_t> stored(f.size());
		ggml_backend_tensor_get(t, stored.data(), 0, ggml_nbytes(t));
		ggml_fp16_to_fp32_row(stored.data(), f.data(), n);
	} else if (t->type == GGML_TYPE_BF16) {
		std::vector<ggml_bf16_t> stored(f.size());
		ggml_backend_tensor_get(t, stored.data(), 0, ggml_nbytes(t));
		ggml_bf16_to_fp32_row(stored.data(), f.data(), n);
	} else {
		std::println(stderr, "dump-ref: {} has type {}, skipped", t->name, ggml_type_name(t->type));
		return true;
	}
	std::string path = d.dir + "/" + t->name + ".f32";
	FILE *fp = open_file(path, "wb");
	if (fwrite(f.data(), sizeof(float), f.size(), fp) != f.size())
		throw std::system_error(errno, std::generic_category(), std::format("cannot write {}", path));
	fclose(fp);
	std::println(d.index, "{} {} {} {} {}", t->name, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
	return true;
}

static void start_step(Dump &d, const std::string &root, int k, int steps, int from_step)
{
	if (d.index)
		fclose(d.index);
	d.index = nullptr;
	d.dir.clear();
	if (k > steps || k < from_step)
		return;
	d.dir = root + "/step" + std::to_string(k);
	make_dirs(d.dir);
	d.index = open_file(d.dir + "/index.txt", "w");
}

static void top5(FILE *f, const float *logits, int n_vocab, llama_token *best)
{
	common::IndexedVector<int> idx(n_vocab);
	for (int i = 0; i < n_vocab; i++)
		idx[i] = i;
	std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
	*best = idx[0];
	std::print(f, "{}", idx[0]);
	for (int i = 0; i < 5; i++)
		std::print(f, " {}:{:.4f}", idx[i], logits[idx[i]]);
	std::println(f, "");
}

}  // namespace experiments

using namespace experiments;

int main(int argc, char **argv)
try {
	std::string model_path, out, prompt = "The history of distributed computing begins with";
	std::string names = "hc_init,l_last-,ffn_out-,ffn_moe_probs-,result_norm,result_output";
	Dump d;
	int n_gen = 64, threads = 16, steps = 2, n_ctx = 2048, from_step = 0;
	for (common::Arguments given(argc, argv); given.next_option();) {
		const std::string &a = given.option();
		if (a == "-m")
			model_path = given.text();
		else if (a == "-o")
			out = given.text();
		else if (a == "-p")
			prompt = given.text();
		else if (a == "-f") {
			FILE *pf = open_file(given.text(), "rb");
			prompt.clear();
			char buf[65536];
			for (size_t n; (n = fread(buf, 1, sizeof(buf), pf)) > 0;)
				prompt.append(buf, n);
			fclose(pf);
		} else if (a == "-c")
			n_ctx = to_number<int>(given.text(), given.option());
		else if (a == "--from-step")
			from_step = to_number<int>(given.text(), given.option());
		else if (a == "-n")
			n_gen = to_number<int>(given.text(), given.option());
		else if (a == "-t")
			threads = to_number<int>(given.text(), given.option());
		else if (a == "--steps")
			steps = to_number<int>(given.text(), given.option());
		else if (a == "--names")
			names = given.text();
		else if (a == "--layers")
			d.layers = given.rising_numbers(0);
		else
			throw std::invalid_argument(
				"usage: dump-ref -m model.gguf -o dir [-p prompt | -f file] [-n 64] [-t 16] [-c 2048] "
				"[--steps 2] [--from-step 0] [--names ...] [--layers ...]");
	}
	if (model_path.empty() || out.empty())
		throw std::invalid_argument("-m and -o are required");
	make_dirs(out);

	for (size_t s = 0, e; s <= names.size(); s = e + 1) {
		e = names.find(',', s);
		if (e == std::string::npos)
			e = names.size();
		if (e > s)
			d.names.push_back(names.substr(s, e - s));
	}

	llama_backend_init();
	llama_model_params mp = llama_model_default_params();
	mp.n_gpu_layers = 0;
	llama_model *model = llama_model_load_from_file(model_path.c_str(), mp);
	if (!model)
		throw std::runtime_error(std::format("cannot load {}", model_path));
	const llama_vocab *vocab = llama_model_get_vocab(model);
	int n_vocab = llama_vocab_n_tokens(vocab);
	const int prompt_bytes = common::narrow<int>(prompt.size());
	int n_prompt = -llama_tokenize(vocab, prompt.c_str(), prompt_bytes, nullptr, 0, true, true);
	if (n_prompt + n_gen > n_ctx)
		throw std::invalid_argument(
			std::format("{} prompt tokens and {} to generate do not fit -c {}", n_prompt, n_gen, n_ctx));
	std::vector<llama_token> toks(static_cast<size_t>(n_prompt));
	llama_tokenize(vocab, prompt.c_str(), prompt_bytes, toks.data(), n_prompt, true, true);

	llama_context_params cp = llama_context_default_params();
	cp.n_ctx = common::narrow<uint32_t>(n_ctx);
	constexpr int batch_tokens = 512;
	cp.n_batch = cp.n_ubatch = batch_tokens;
	cp.n_threads = cp.n_threads_batch = threads;
	cp.cb_eval = on_tensor;
	cp.cb_eval_user_data = &d;
	llama_context *ctx = llama_init_from_model(model, cp);
	if (!ctx)
		throw std::runtime_error("cannot create the context");

	FILE *tf = open_file(out + "/tokens.txt", "w");
	std::print(tf, "prompt");
	for (auto t : toks)
		std::print(tf, " {}", t);
	std::println(tf, "");

	// the prompt in batches of n_ubatch tokens, as llama.cpp would split one big batch; every
	// position outputs logits, so that nothing is cropped (llama.cpp crops at the last layer
	// otherwise, which changes its computation)
	llama_batch_ext *batch = llama_batch_ext_init(ctx);
	start_step(d, out, 0, steps, from_step);
	for (int b0 = 0; b0 < n_prompt; b0 += batch_tokens) {
		llama_batch_ext_clear(batch);
		for (int i = b0; i < n_prompt && i < b0 + batch_tokens; i++) {
			int idx = llama_batch_ext_add_token(batch, 0, toks[static_cast<size_t>(i)]);
			llama_pos pos = i;
			llama_batch_ext_set_pos(batch, idx, &pos);
			llama_batch_ext_set_output_logits(batch, idx, true);
		}
		if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
			throw std::runtime_error("prefill failed");
	}
	llama_token next;
	top5(tf, llama_get_logits_ith(ctx, -1), n_vocab, &next);
	for (int k = 1; k < n_gen; k++) {
		llama_batch_ext_clear(batch);
		int idx = llama_batch_ext_add_token(batch, 0, next);
		llama_pos pos = n_prompt + k - 1;
		llama_batch_ext_set_pos(batch, idx, &pos);
		llama_batch_ext_set_output_logits(batch, idx, true);
		start_step(d, out, k, steps, from_step);
		if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
			throw std::runtime_error(std::format("decode step {} failed", k));
		top5(tf, llama_get_logits_ith(ctx, -1), n_vocab, &next);
	}
	start_step(d, out, steps + 1, steps, from_step);
	fclose(tf);
	llama_batch_ext_free(batch);
	llama_free(ctx);
	llama_model_free(model);
	std::println(stderr, "dump-ref: {} prompt tokens, {} generated, tensors of {} steps in {}", n_prompt, n_gen,
		steps + 1, out);
	return 0;
} catch (const std::exception &error) {
	std::println(stderr, "dump-ref: {}", error.what());
	return 1;
}
