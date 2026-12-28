#include "model/tensor_part.h"

#include <cstring>
#include <format>
#include <stdexcept>

namespace model {

size_t span(const ggml_tensor *t, int dim, int64_t n)
{
	return dim == 0 ? ggml_row_size(t->type, n) : (size_t)n * t->nb[dim];
}

TensorPart part_of(const std::string &name, const TensorInfo &ti, const TensorRanges &ranges)
{
	const ggml_tensor *t = ti.meta;
	TensorPart part;
	part.n_dims = ggml_n_dims(t);
	for (int d = 0; d < 4; d++)
		part.ne[d] = t->ne[d];
	part.nbytes = ti.nbytes;
	part.offset = ti.offset;
	part.ranges = ranges;
	const TensorRanges &c = part.ranges;
	if (c.dim < 0)
		return part;
	if (c.dim >= part.n_dims || c.segs.empty())
		throw std::logic_error(std::format(
			"{}: ranges along dimension {} of a {}-dimensional tensor", name, c.dim, part.n_dims));
	int64_t n = 0, prev = 0;
	for (auto [lo, hi] : c.segs) {
		if (lo < prev || hi <= lo || hi > t->ne[c.dim] ||
			(c.dim == 0 && (lo % ggml_blck_size(t->type) || hi % ggml_blck_size(t->type))))
			throw std::logic_error(std::format("{}: segment {}-{} along dimension {} of {} (blocks of {})",
				name, lo, hi, c.dim, t->ne[c.dim], ggml_blck_size(t->type)));
		n += hi - lo;
		prev = hi;
	}
	if (c.segs.size() == 1 && n == t->ne[c.dim])
		return part;
	part.whole = false;
	part.ne[c.dim] = n;
	for (int d = c.dim + 1; d < 4; d++)
		part.outer *= t->ne[d];
	if (c.dim == 0)  // along a row: every row (and every matrix of a stack) gives its segments
		part.outer = t->ne[1] * t->ne[2] * t->ne[3];
	part.stride = c.dim == 0 ? t->nb[1] : (c.dim == 3 ? ti.nbytes : t->nb[c.dim + 1]);
	part.nbytes = part.outer * span(t, c.dim, n);
	part.contiguous = c.segs.size() == 1 && part.outer == 1;
	part.offset = ti.offset + span(t, c.dim, c.segs[0].first);
	return part;
}

void gather(const ggml_tensor *t, const TensorPart &part, const char *src, char *dst)
{
	for (size_t o = 0; o < part.outer; o++)
		for (auto [lo, hi] : part.ranges.segs) {
			const size_t n = span(t, part.ranges.dim, hi - lo);
			memcpy(dst, src + o * part.stride + span(t, part.ranges.dim, lo), n);
			dst += n;
		}
}

uint64_t tensor_buffer_bytes(const std::string &name, const TensorInfo &ti, const TensorRanges &c)
{
	return GGML_PAD(part_of(name, ti, c).nbytes, 32);  // TENSOR_ALIGNMENT: the CPU buffers' (and CPU_REPACK's)
}

bool may_repack(const TensorPart &part) { return part.whole || part.ranges.dim == 2; }

bool may_repack(const std::string &name, const TensorInfo &ti, const TensorRanges &c)
{
	return may_repack(part_of(name, ti, c));
}

}  // namespace model
