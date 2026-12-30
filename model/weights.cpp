#include "model/weights.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>

#include "common/find_in.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "model/direct_read.h"
#include "model/ggml_log.h"
#include "model/tensor_part.h"

namespace model {

namespace {

ggml_context_ptr meta_ctx(size_t n)
{
	ggml_init_params ip = { .mem_size = ggml_tensor_overhead() * (n + 1), .mem_buffer = nullptr, .no_alloc = true };
	return ggml_context_ptr(ggml_init(ip));
}

// One piece of filling a tensor's part: a range of the file is read, and the next bytes of the part are set from it.
struct FillPiece {
	size_t file_offset = 0, read_bytes = 0;
	size_t set_offset = 0, set_bytes = 0;  // in the part
	// Above 0: the bytes are whole experts of a repacked stack, set through a view of those experts.
	size_t first_expert = 0, expert_count = 0;
	// Above 0: the read is of so many blocks above the part's dimension, and what is set is their segments,
	// gathered.
	size_t block_count = 0;
};

// A repacked stack of experts is set a window of whole experts at a time
bool by_experts(const TensorPart &part) { return part.ne[2] > 1 && part.ne[3] == 1 && part.ne[1] % 8 == 0; }

// the experts a window holds: at least one
size_t experts_per_window(size_t per) { return std::max<size_t>(1, load_window / per); }

// the blocks above a part's dimension the window holds when they are gathered (a block no larger than the window)
size_t blocks_per_window(const TensorPart &part) { return std::min(part.outer, load_window / part.stride); }

// How a tensor's part is set from the file's bytes: its pieces, in order, given to `piece` until it returns false (then
// this does). Weights::load does each piece, and fill_buffers sizes its buffers by the same ones.
//   a repacked stack of experts  a window of whole experts at a time (by_experts: the repack's groups of 8 rows never
//                                span two experts)
//   another repacked tensor      at once: CPU_REPACK takes a whole tensor
//   one range of the file        a window at a time
//   several ranges               as many blocks above the part's dimension as the window holds, their segments
//                                gathered; a block larger than the window segment by segment
// meta, tensor_offset: of the whole tensor in the file.
[[nodiscard]] bool for_each_fill_piece(const ggml_tensor *meta, size_t tensor_offset, const TensorPart &part,
	bool repacked, const std::function<bool(const FillPiece &)> &piece)
{
	if (repacked && by_experts(part)) {
		const size_t experts = static_cast<size_t>(part.ne[2]);
		const size_t per = part.nbytes / experts;  // one expert's bytes
		const size_t window = experts_per_window(per);
		for (size_t e = 0; e < experts; e += window) {
			const size_t n = std::min(window, experts - e);
			if (!piece({ .file_offset = part.offset + e * per,
				    .read_bytes = n * per,
				    .set_offset = e * per,
				    .set_bytes = n * per,
				    .first_expert = e,
				    .expert_count = n }))
				return false;
		}
		return true;
	}
	if (part.contiguous) {
		const size_t window = repacked ? part.nbytes : load_window;
		for (size_t o = 0; o < part.nbytes; o += window) {
			const size_t n = std::min(window, part.nbytes - o);
			if (!piece({ .file_offset = part.offset + o,
				    .read_bytes = n,
				    .set_offset = o,
				    .set_bytes = n }))
				return false;
		}
		return true;
	}
	const int dim = part.ranges.dim;
	size_t to = 0;
	if (part.stride > load_window) {
		for (size_t o = 0; o < part.outer; o++)
			for (auto [lo, hi] : part.ranges.segs) {
				const size_t n = span(meta, dim, hi - lo);
				if (!piece({ .file_offset = tensor_offset + o * part.stride + span(meta, dim, lo),
					    .read_bytes = n,
					    .set_offset = to,
					    .set_bytes = n }))
					return false;
				to += n;
			}
		return true;
	}
	const size_t per = part.nbytes / part.outer;  // a block's bytes of the part
	for (size_t o = 0; o < part.outer;) {
		const size_t count = std::min(part.outer - o, blocks_per_window(part));
		if (!piece({ .file_offset = tensor_offset + o * part.stride,
			    .read_bytes = count * part.stride,
			    .set_offset = to,
			    .set_bytes = count * per,
			    .block_count = count }))
			return false;
		to += count * per;
		o += count;
	}
	return true;
}

LoadBuffers fill_buffers(const TensorInfo &ti, const TensorPart &part, bool repacked)
{
	uint64_t max_read_bytes = 0;  // the most of the file it reads at once
	LoadBuffers b;
	// (it goes through every piece: this one stops it nowhere)
	(void)for_each_fill_piece(ti.meta, ti.offset, part, repacked, [&](const FillPiece &piece) {
		max_read_bytes = std::max<uint64_t>(max_read_bytes, piece.read_bytes);
		if (piece.block_count)
			b.gather = std::max<uint64_t>(b.gather, piece.set_bytes);
		return true;
	});
	b.read = DirectFiles::buffer_bytes_for(max_read_bytes);
	return b;
}

// A held tensor as a load takes it.
struct PlannedTensor {
	const std::string *name;
	const TensorInfo *info;
	TensorPart part;
	Place place;
};

// In the order of the names.
std::vector<PlannedTensor> plan_of(const TensorIndex &file, const HeldTensors &held, int n_used, const Placing &placing)
{
	std::vector<PlannedTensor> plan;
	for (const auto &[name, tensor] : held) {
		const TensorInfo &info = file.get(name);
		const TensorPart part = part_of(name, info, tensor.ranges);
		plan.push_back({ &name, &info, part, placing.place_of(info.meta->type, part, tensor, n_used) });
	}
	return plan;
}

// Sets one piece of tensor t (named `name`) from the file's bytes.
void set_piece(ggml_tensor *t, const std::string &name, const PlannedTensor &planned, const FillPiece &piece,
	DirectFiles &files, std::vector<char> &gathered)
{
	const char *bytes = files.read(planned.info->file, piece.file_offset, piece.read_bytes);
	if (piece.expert_count) {
		// (named as the tensor: ggml tells of its repack once, RepeatedLogFilter)
		const ggml_init_params vp = {
			.mem_size = ggml_tensor_overhead(), .mem_buffer = nullptr, .no_alloc = true
		};
		const ggml_context_ptr view_context(ggml_init(vp));
		ggml_tensor *v = ggml_view_3d(view_context.get(), t, t->ne[0], t->ne[1],
			static_cast<int64_t>(piece.expert_count), t->nb[1], t->nb[2], piece.first_expert * t->nb[2]);
		ggml_set_name(v, name.c_str());
		if (ggml_backend_view_init(v) != GGML_STATUS_SUCCESS || ggml_nbytes(v) != piece.set_bytes)
			throw std::runtime_error(std::format("{}: cannot set experts {}-{} through a view", name,
				piece.first_expert, piece.first_expert + piece.expert_count));
		ggml_backend_tensor_set(v, bytes, 0, piece.set_bytes);
		return;
	}
	if (piece.block_count) {
		TensorPart some = planned.part;
		some.outer = piece.block_count;
		if (piece.set_bytes > gathered.size())
			throw std::logic_error(std::format(
				"{}: {} bytes to gather into a buffer of {}", name, piece.set_bytes, gathered.size()));
		gather(planned.info->meta, some, bytes, gathered.data());
		bytes = gathered.data();
	}
	ggml_backend_tensor_set(t, bytes, piece.set_offset, piece.set_bytes);
}

}  // namespace

LoadBuffers load_buffers(const std::string &name, const TensorInfo &ti, const TensorRanges &c, bool repacked)
{
	return fill_buffers(ti, part_of(name, ti, c), repacked);
}

ggml_backend_buffer_t no_data_buffer()
{
	alignas(64) static char none[64];
	static ggml_backend_buffer_t b = ggml_backend_cpu_buffer_from_ptr(none, sizeof(none));
	return b;
}

std::vector<PlacedTensor> Weights::placed(const TensorIndex &file, const HeldTensors &held, int n_used)
{
	const Placing placing;
	std::vector<PlacedTensor> out;
	for (const PlannedTensor &planned : plan_of(file, held, n_used, placing)) {
		PlacedTensor p;
		p.name = *planned.name;
		p.buft = ggml_backend_buft_name(placing.buffer_type(planned.place));
		p.type = planned.info->meta->type;
		p.n_dims = planned.part.n_dims;
		for (int d = 0; d < 4; d++)
			p.ne[d] = planned.part.ne[d];
		out.push_back(p);
	}
	return out;
}

void Weights::describe(const TensorIndex &file, const HeldTensors &held, int n_used)
{
	if (ctx_none_ || !index.empty())
		throw std::logic_error("weights described twice, or loaded");
	const std::vector<PlacedTensor> all = placed(file, held, n_used);
	ctx_none_ = meta_ctx(all.size());
	for (const PlacedTensor &p : all) {
		ggml_tensor *t = ggml_new_tensor(ctx_none_.get(), p.type, p.n_dims, p.ne);
		ggml_set_name(t, p.name.c_str());
		t->buffer = no_data_buffer();
		index[p.name] = t;
	}
}

void Weights::load(const TensorIndex &file, const HeldTensors &held, int n_used)
{
	(void)load(file, held, n_used, nullptr);  // true: nothing says to stop
}

// The tensors are made in their two contexts and each context's buffer allocated; then each tensor is filled, piece
// by piece (repacking happens as the data is set). The read and gather buffers are made once, as large as the largest
// piece needs, and freed when the load returns.
bool Weights::load(const TensorIndex &file, const HeldTensors &held, int n_used, const std::function<bool()> &stop)
{
	const Placing placing;
	const auto stopped = [&] { return stop && stop(); };
	const std::vector<PlannedTensor> plan = plan_of(file, held, n_used, placing);
	size_t repacked_count = 0;
	buffers = {};
	for (const PlannedTensor &planned : plan) {
		repacked_count += planned.place == Place::repacked;
		buffers.update_max(fill_buffers(*planned.info, planned.part, planned.place == Place::repacked));
	}
	const size_t private_count = plan.size() - repacked_count;

	ctx_priv_ = meta_ctx(private_count);
	ctx_repack_ = meta_ctx(repacked_count);
	std::vector<ggml_tensor *> tensors;
	for (const PlannedTensor &planned : plan) {
		ggml_context *context = planned.place == Place::repacked ? ctx_repack_.get() : ctx_priv_.get();
		ggml_tensor *t =
			ggml_new_tensor(context, planned.info->meta->type, planned.part.n_dims, planned.part.ne);
		ggml_set_name(t, planned.name->c_str());
		index[*planned.name] = t;
		tensors.push_back(t);
		bytes += planned.part.nbytes;
	}
	if (private_count) {
		buf_priv_.reset(
			ggml_backend_alloc_ctx_tensors_from_buft(ctx_priv_.get(), ggml_backend_cpu_buffer_type()));
		if (!buf_priv_)
			throw std::runtime_error(std::format("cannot allocate {} private tensors", private_count));
	}
	if (repacked_count) {
		buf_repack_.reset(ggml_backend_alloc_ctx_tensors_from_buft(
			ctx_repack_.get(), placing.buffer_type(Place::repacked)));
		if (!buf_repack_)
			throw std::runtime_error("cannot allocate the CPU_REPACK buffer");
	}

	DirectFiles files(file.paths, buffers.read);
	std::vector<char> gathered(buffers.gather);
	for (size_t i = 0; i < plan.size(); i++) {
		const PlannedTensor &planned = plan[i];
		const std::string &name = *planned.name;
		const bool is_repacked = planned.place == Place::repacked;
		if (stopped())
			return false;
		if (is_repacked && !planned.part.contiguous)
			throw std::logic_error(
				std::format("{}: a repacked tensor's part must be one range of its bytes", name));
		std::optional<RepeatedLogFilter> once;
		if (is_repacked && by_experts(planned.part))
			once.emplace();
		size_t set_bytes = 0;
		const bool is_whole = for_each_fill_piece(planned.info->meta, planned.info->offset, planned.part,
			is_repacked, [&](const FillPiece &piece) {
			if (piece.set_offset > 0 && stopped())
				return false;
			set_piece(tensors[i], name, planned, piece, files, gathered);
			set_bytes += piece.set_bytes;
			return true;
		});
		if (!is_whole)
			return false;
		if (set_bytes != planned.part.nbytes)
			throw std::logic_error(
				std::format("{}: {} bytes of a part of {} set", name, set_bytes, planned.part.nbytes));
		(is_repacked ? repacked : as_in_file) += planned.part.nbytes;
	}
	return true;
}

ggml_tensor *Weights::find(const std::string &name) const
{
	ggml_tensor *const *tensor = common::find_in(index, name);
	return tensor ? *tensor : nullptr;
}

ggml_tensor *Weights::get(const std::string &name) const
{
	ggml_tensor *t = find(name);
	if (!t)
		throw std::logic_error(std::format("weight {} not loaded", name));
	return t;
}

}  // namespace model
