#include "model/weights.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <system_error>

#include "ggml-alloc.h"
#include "ggml-cpu.h"

namespace model {

static ggml_backend_buffer_type_t cpu_repack_buft(ggml_backend_dev_t dev)
{
	ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
	auto fn = (ggml_backend_dev_get_extra_bufts_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
	if (!fn)
		return nullptr;
	for (ggml_backend_buffer_type_t *p = fn(dev); p && *p; p++)
		if (!strcmp(ggml_backend_buft_name(*p), "CPU_REPACK"))
			return *p;
	return nullptr;
}

// does the CPU device run a matrix product with this weight in buft? (asked the way llama.cpp asks)
static bool repack_supported(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft, const ggml_tensor *meta, bool id,
			     int n_used)
{
	ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
	ggml_context *c = ggml_init(ip);
	ggml_tensor *w = ggml_dup_tensor(c, meta);
	ggml_tensor *op;
	if (id) {
		ggml_tensor *b = ggml_new_tensor_3d(c, GGML_TYPE_F32, w->ne[0], n_used, 512);
		op = ggml_mul_mat_id(c, w, b, ggml_new_tensor_2d(c, GGML_TYPE_I32, n_used, 512));
	} else
		op = ggml_mul_mat(c, w, ggml_new_tensor_2d(c, GGML_TYPE_F32, w->ne[0], 512));
	ggml_backend_buffer_t dummy = ggml_backend_buft_alloc_buffer(buft, 0);
	w->buffer = dummy;
	bool ok = ggml_backend_dev_supports_op(dev, op);
	w->buffer = nullptr;
	ggml_backend_buffer_free(dummy);
	ggml_free(c);
	return ok;
}

static ggml_context *meta_ctx(size_t n)
{
	ggml_init_params ip = { ggml_tensor_overhead() * (n + 1), nullptr, true };
	return ggml_init(ip);
}

namespace {

// A buffer for reads that bypass the page cache (O_DIRECT): aligned, made once as large as a load's largest
// read (LoadBuffers::read).
struct DirectReadBuffer {
	char *p = nullptr;
	size_t cap = 0;
	~DirectReadBuffer() { free(p); }
	void make(size_t n)
	{
		if (int e = n ? posix_memalign((void **)&p, direct_align, n) : 0)
			throw std::system_error(e, std::generic_category(), std::format("cannot allocate {} bytes to read weights into",
			                                                                n));
		cap = n;
	}
	char *get(size_t n)
	{
		if (n > cap)
			throw std::logic_error(std::format("a read of {} bytes into a buffer of {}", n, cap));
		return p;
	}
	static constexpr size_t direct_align = 4096;
	// the most a read of n bytes takes of it: whole aligned blocks around them
	static size_t span(size_t n) { return (n + direct_align - 1) / direct_align * direct_align + direct_align; }
};

// The part of a tensor a node loads (TensorRanges) and where its bytes are: one contiguous range of the
// file (offset, nbytes), or segments gathered from the whole tensor (gather()).
struct TensorPart {
	int64_t ne[4];
	int n_dims;
	size_t nbytes;
	bool whole = true, contiguous = true;
	size_t offset;		// if contiguous
	TensorRanges ranges;
	size_t outer = 1, stride = 0;	// gather: blocks of the dimensions above its dimension, their stride
};

// While it lives, a line ggml logs at its debug level the same as the one before is dropped: ggml tells of a
// tensor it repacks each time it is given bytes of it, and a tensor set a window at a time (through views named
// as it) is told of once, as one set at once is
struct RepeatedLogFilter {
	ggml_log_callback was = nullptr;
	void *was_data = nullptr;
	std::string last;

	RepeatedLogFilter()
	{
		ggml_log_get(&was, &was_data);
		ggml_log_set(pass, this);
	}
	~RepeatedLogFilter() { ggml_log_set(was, was_data); }
	RepeatedLogFilter(const RepeatedLogFilter &) = delete;
	RepeatedLogFilter &operator=(const RepeatedLogFilter &) = delete;
	static void pass(ggml_log_level level, const char *text, void *self)
	{
		auto *d = (RepeatedLogFilter *)self;
		if (level == GGML_LOG_LEVEL_DEBUG) {
			if (d->last == text)
				return;
			d->last = text;
		}
		d->was(level, text, d->was_data);
	}
};

// The model's files as a load reads them, each opened at its first read and closed when the load is over (however it
// ends). A read takes n bytes of a file at offset straight from the disk (O_DIRECT: whole aligned blocks around them),
// not through the page cache: the copy in the node's memory is what counts (a real node reads its storage, it has no
// host's disk cache), and a load does not wait for the kernel to reclaim cache when the host's memory is short. Where
// O_DIRECT is refused, an ordinary read whose pages are then dropped from the cache.
struct ModelFiles {
	const GgufModel &m;
	DirectReadBuffer buf;
	std::vector<int> fds;
	std::vector<bool> direct;

	ModelFiles(const GgufModel &m_, size_t buffer) : m(m_), fds(m_.paths.size(), -1), direct(m_.paths.size(), false)
	{
		buf.make(buffer);
	}
	~ModelFiles()
	{
		for (int fd : fds)
			if (fd >= 0)
				close(fd);
	}
	ModelFiles(const ModelFiles &) = delete;
	ModelFiles &operator=(const ModelFiles &) = delete;

	// where the bytes are, in buf
	const char *read(int file, size_t offset, size_t n)
	{
		int &fd = fds[file];
		if (fd < 0) {
			fd = open(m.paths[file].c_str(), O_RDONLY | O_DIRECT);
			direct[file] = fd >= 0;
			if (fd < 0 && (fd = open(m.paths[file].c_str(), O_RDONLY)) < 0)
				throw std::system_error(errno, std::generic_category(), std::format("cannot open {}",
				                                                                    m.paths[file]));
		}
		const size_t A = DirectReadBuffer::direct_align, lo = offset / A * A, hi = (offset + n + A - 1) / A * A;
		char *p = buf.get(hi - lo);
		for (size_t done = 0; lo + done < offset + n;) {
			const ssize_t r = pread(fd, p + done, hi - lo - done, lo + done);
			if (r < 0 && errno == EINVAL && direct[file]) {	// not on this file system after all
				close(fd);
				if ((fd = open(m.paths[file].c_str(), O_RDONLY)) < 0)
					throw std::system_error(errno, std::generic_category(), std::format("cannot open {}",
					                                                                    m.paths[file]));
				direct[file] = false;
				continue;
			}
			if (r < 0)
				throw std::system_error(errno, std::generic_category(), std::format("cannot read {}",
				                                                                    m.paths[file]));
			if (r == 0)	// the file ends before the tensor's bytes
				throw std::runtime_error(std::format("cannot read {}", m.paths[file]));
			done += r;
		}
		if (!direct[file])
			posix_fadvise(fd, offset, n, POSIX_FADV_DONTNEED);
		return p + (offset - lo);
	}
};

} // namespace

Weights::~Weights()
{
	for (ggml_backend_buffer_t b : { buf_priv, buf_repack })
		if (b)
			ggml_backend_buffer_free(b);
	for (ggml_backend_buffer_t b : map_bufs)
		if (b)
			ggml_backend_buffer_free(b);
	for (size_t s = 0; s < maps.size(); s++)
		if (maps[s])
			munmap(maps[s], map_sizes[s]);
	for (ggml_context *c : { ctx_map, ctx_priv, ctx_repack, ctx_none })
		if (c)
			ggml_free(c);
}

ggml_backend_buffer_t no_data_buffer()
{
	alignas(64) static char none[64];
	static ggml_backend_buffer_t b = ggml_backend_cpu_buffer_from_ptr(none, sizeof(none));
	return b;
}

void Weights::describe(const GgufModel &m, const WeightSpec &spec)
{
	if (ctx_none || !index.empty())
		throw std::logic_error("weights described twice, or loaded");
	const std::vector<PlacedTensor> all = placed(m, spec);
	ctx_none = meta_ctx(all.size());
	for (const PlacedTensor &p : all) {
		ggml_tensor *t = ggml_new_tensor(ctx_none, p.type, p.n_dims, p.ne);
		ggml_set_name(t, p.name.c_str());
		t->buffer = no_data_buffer();
		index[p.name] = t;
	}
}

static size_t span(const ggml_tensor *t, int dim, int64_t n)	// bytes of n indices along dim
{
	return dim == 0 ? ggml_row_size(t->type, n) : (size_t)n * t->nb[dim];
}

static TensorPart part_of(const std::string &name, const TensorInfo &ti, const TensorRanges &ranges)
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
		throw std::logic_error(std::format("{}: ranges along dimension {} of a {}-dimensional tensor", name,
		                                   c.dim, part.n_dims));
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
	if (c.dim == 0)		// along a row: every row (and every matrix of a stack) gives its segments
		part.outer = t->ne[1] * t->ne[2] * t->ne[3];
	part.stride = c.dim == 0 ? t->nb[1] : (c.dim == 3 ? ti.nbytes : t->nb[c.dim + 1]);
	part.nbytes = part.outer * span(t, c.dim, n);
	part.contiguous = c.segs.size() == 1 && part.outer == 1;
	part.offset = ti.offset + span(t, c.dim, c.segs[0].first);
	return part;
}

static TensorPart part_of(const std::string &name, const TensorInfo &ti, const WeightSpec &spec)
{
	return part_of(name, ti, spec.ranges ? spec.ranges(name) : TensorRanges{});
}

uint64_t held_bytes(const std::string &name, const TensorInfo &ti, const TensorRanges &c)
{
	return GGML_PAD(part_of(name, ti, c).nbytes, 32);	// TENSOR_ALIGNMENT: the CPU buffers' (and CPU_REPACK's)
}

static bool repack_part(const TensorPart &part)
{
	return part.whole || part.ranges.dim == 2;
}

bool may_repack(const std::string &name, const TensorInfo &ti, const TensorRanges &c)
{
	return repack_part(part_of(name, ti, c));
}

// A repacked stack of experts is set a window of whole experts at a time (load())
static bool by_experts(const TensorPart &part)
{
	return part.ne[2] > 1 && part.ne[3] == 1 && part.ne[1] % 8 == 0;
}

// the experts a window holds: at least one
static int64_t experts_a_window(size_t per)
{
	return std::max<int64_t>(1, (int64_t)(load_window / per));
}

// the blocks above a part's dimension the window holds when they are gathered (a block no larger than the window)
static size_t blocks_a_window(const TensorPart &part)
{
	return std::min(part.outer, load_window / part.stride);
}

// How Weights::load sets a tensor's part from the file's bytes: one way each, decided here alone, and what each
// takes (load_buffers)
enum class LoadMethod {
	experts,	// a repacked stack of experts, a window of whole experts at a time, each through a view
	at_once,	// one range set at once: repacked (CPU_REPACK takes a whole tensor) or from the file's mapping
	windowed,	// one range, a window at a time
	segments,	// a part whose blocks above its dimension are each larger than the window: its segments one by one
	gathered,	// a part's segments of as many blocks above its dimension as the window holds, gathered into one buffer
};

static LoadMethod method_of(const TensorPart &part, bool repacked, bool from_map)
{
	if (repacked && !from_map && by_experts(part))
		return LoadMethod::experts;
	if (part.contiguous)
		return repacked || from_map ? LoadMethod::at_once : LoadMethod::windowed;
	return part.stride > load_window ? LoadMethod::segments : LoadMethod::gathered;
}

LoadBuffers load_buffers(const std::string &name, const TensorInfo &ti, const TensorRanges &c, bool repacked, bool mapped)
{
	const TensorPart part = part_of(name, ti, c);
	uint64_t at_once = 0;	// the most of the file it reads at once
	LoadBuffers b;
	switch (method_of(part, repacked, mapped)) {
	case LoadMethod::experts: {
		const size_t per = part.nbytes / (size_t)part.ne[2];
		at_once = (size_t)std::min(experts_a_window(per), part.ne[2]) * per;
		break;
	}
	case LoadMethod::at_once:
		at_once = part.nbytes;
		break;
	case LoadMethod::windowed:
		at_once = std::min(load_window, part.nbytes);
		break;
	case LoadMethod::segments:
		for (auto [lo, hi] : part.ranges.segs)
			at_once = std::max<uint64_t>(at_once, span(ti.meta, part.ranges.dim, hi - lo));
		break;
	case LoadMethod::gathered:
		at_once = blocks_a_window(part) * part.stride;
		b.gather = blocks_a_window(part) * (part.nbytes / part.outer);
		break;
	}
	if (!mapped)		// read through the buffer, whole aligned blocks around it
		b.read = DirectReadBuffer::span(at_once);
	return b;
}

// a part that is not contiguous, from the whole tensor's bytes
static void gather(const ggml_tensor *t, const TensorPart &part, const char *src, char *dst)
{
	for (size_t o = 0; o < part.outer; o++)
		for (auto [lo, hi] : part.ranges.segs) {
			const size_t n = span(t, part.ranges.dim, hi - lo);
			memcpy(dst, src + o * part.stride + span(t, part.ranges.dim, lo), n);
			dst += n;
		}
}

namespace {
enum Where { where_mapped, where_copied, where_repacked };
}

// where each tensor spec wants goes
static std::vector<std::pair<std::string, Where>> places(const GgufModel &m, const WeightSpec &spec,
							 ggml_backend_dev_t dev, ggml_backend_buffer_type_t repack)
{
	std::vector<std::pair<std::string, Where>> plan;
	ggml_context *probe_ctx = meta_ctx(m.tensors.size());	// shapes of the parts, for the repack probe
	for (const auto &[name, t] : m.tensors) {
		if (!spec.want(name))
			continue;
		const TensorPart part = part_of(name, t, spec);
		Where w = !spec.private_mem && part.contiguous ? where_mapped : where_copied;
		ggml_tensor *probe_meta = ggml_new_tensor(probe_ctx, t.meta->type, part.n_dims, part.ne);
		if (repack && spec.repackable(name) && repack_part(part) &&
		    repack_supported(dev, repack, probe_meta, spec.is_id(name), spec.n_used))
			w = where_repacked;
		plan.push_back({ name, w });
	}
	ggml_free(probe_ctx);
	return plan;
}

std::vector<PlacedTensor> Weights::placed(const GgufModel &m, const WeightSpec &spec)
{
	ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
	ggml_backend_buffer_type_t repack = dev ? cpu_repack_buft(dev) : nullptr;
	alignas(64) static char one[64];
	ggml_backend_buffer_t mapping = ggml_backend_cpu_buffer_from_ptr(one, sizeof(one));	// for its type's name
	const std::string names[3] = { ggml_backend_buft_name(ggml_backend_buffer_get_type(mapping)),
				       ggml_backend_buft_name(ggml_backend_cpu_buffer_type()),
				       repack ? ggml_backend_buft_name(repack) : "" };
	ggml_backend_buffer_free(mapping);
	std::vector<PlacedTensor> out;
	for (const auto &[name, w] : places(m, spec, dev, repack)) {
		const TensorInfo &ti = m.tensors.at(name);
		const TensorPart part = part_of(name, ti, spec);
		PlacedTensor p;
		p.name = name;
		p.buft = names[w];
		p.type = ti.meta->type;
		p.n_dims = part.n_dims;
		for (int d = 0; d < 4; d++)
			p.ne[d] = part.ne[d];
		out.push_back(p);
	}
	return out;
}

bool Weights::load(const GgufModel &m, const WeightSpec &spec)
{
	ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
	ggml_backend_buffer_type_t repack = dev ? cpu_repack_buft(dev) : nullptr;
	auto stopped = [&] { return spec.stop && spec.stop(); };

	const std::vector<std::pair<std::string, Where>> plan = places(m, spec, dev, repack);
	size_t n[3] = { 0, 0, 0 };
	std::vector<bool> file_mapped(m.paths.size(), false);
	for (const auto &[name, w] : plan) {
		n[w]++;
		if (w == where_mapped)
			file_mapped[m.tensors.at(name).file] = true;
	}

	// in mmap mode a file mapped for the tensors placed in it gives the rest their bytes too
	auto from_map = [&](int file) { return file_mapped[file] && !spec.private_mem; };
	buffers = {};	// every tensor set from the file's bytes (one placed in a mapping takes none)
	for (const auto &[name, w] : plan) {
		const TensorInfo &ti = m.tensors.at(name);
		if (w != where_mapped)
			buffers.most(load_buffers(name, ti, part_of(name, ti, spec).ranges, w == where_repacked,
						  from_map(ti.file)));
	}

	maps.assign(m.paths.size(), nullptr);
	map_sizes.assign(m.paths.size(), 0);
	map_bufs.assign(m.paths.size(), nullptr);
	for (size_t s = 0; s < m.paths.size(); s++) {
		if (!file_mapped[s])
			continue;
		int fd = open(m.paths[s].c_str(), O_RDONLY);
		struct stat st;
		if (fd < 0 || fstat(fd, &st) != 0)
			throw std::system_error(errno, std::generic_category(), std::format("cannot open {}",
			                                                                    m.paths[s]));
		void *p = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
		close(fd);
		if (p == MAP_FAILED)
			throw std::system_error(errno, std::generic_category(), std::format("cannot map {}",
			                                                                    m.paths[s]));
		maps[s] = p;
		map_sizes[s] = st.st_size;
		map_bufs[s] = ggml_backend_cpu_buffer_from_ptr(p, st.st_size);
	}

	ggml_context *ctx[3] = { ctx_map = meta_ctx(n[where_mapped]), ctx_priv = meta_ctx(n[where_copied]),
				 ctx_repack = meta_ctx(n[where_repacked]) };
	for (const auto &[name, w] : plan) {
		const TensorInfo &ti = m.tensors.at(name);
		const TensorPart part = part_of(name, ti, spec);
		ggml_tensor *t = ggml_new_tensor(ctx[w], ti.meta->type, part.n_dims, part.ne);
		ggml_set_name(t, name.c_str());
		index[name] = t;
		bytes += part.nbytes;
		if (w == where_mapped) {
			if (ggml_backend_tensor_alloc(map_bufs[ti.file], t, (char *)maps[ti.file] + part.offset) !=
			    GGML_STATUS_SUCCESS)
				throw std::runtime_error(std::format("cannot place {}", name));
			mapped += part.nbytes;
		}
	}
	if (n[where_copied] && !(buf_priv = ggml_backend_alloc_ctx_tensors_from_buft(ctx_priv, ggml_backend_cpu_buffer_type())))
		throw std::runtime_error(std::format("cannot allocate {} private tensors", n[where_copied]));
	if (n[where_repacked] && !(buf_repack = ggml_backend_alloc_ctx_tensors_from_buft(ctx_repack, repack)))
		throw std::runtime_error("cannot allocate the CPU_REPACK buffer");

	// fill the private and repacked tensors (repacking happens as the data is set). A private tensor's bytes go
	// through a window of at most load_window (a segment larger than it is read whole). CPU_REPACK takes a whole
	// tensor, so a repacked one, a contiguous range of experts, is set a window of whole experts at a time, each
	// through a view of those experts (named as the tensor: ggml tells of its repack once, RepeatedLogFilter); with an
	// expert's rows a multiple of 8 the repack's groups never span two experts, and the bytes are those set at once.
	// Any other repacked tensor is set at once. (In mmap mode the bytes of a file it maps come straight from the
	// mapping.) The read and gather buffers are made once (load_buffers) and freed when the load returns.
	ModelFiles files(m, buffers.read);
	std::vector<char> gathered(buffers.gather);
	for (const auto &[name, w] : plan) {
		if (w == where_mapped)
			continue;
		if (stopped())
			return false;
		const TensorInfo &ti = m.tensors.at(name);
		const TensorPart part = part_of(name, ti, spec);
		ggml_tensor *t = index[name];
		const bool mapped_bytes = from_map(ti.file);
		auto bytes_at = [&](size_t off, size_t n) -> const char * {		// the file's [off, off + n)
			return mapped_bytes ? (char *)maps[ti.file] + off : files.read(ti.file, off, n);
		};
		if (w == where_repacked && !part.contiguous)
			throw std::logic_error(std::format("{}: a repacked tensor's part must be one range of its bytes",
			                                   name));
		const LoadMethod how = method_of(part, w == where_repacked, mapped_bytes);
		if (how == LoadMethod::experts) {
			const size_t per = part.nbytes / (size_t)t->ne[2];		// one expert's bytes
			const int64_t k = experts_a_window(per);
			const ggml_init_params vp = { ggml_tensor_overhead(), nullptr, true };
			RepeatedLogFilter once;
			for (int64_t e = 0; e < t->ne[2]; e += k) {
				if (e > 0 && stopped())
					return false;
				const int64_t n = std::min(k, t->ne[2] - e);
				ggml_context *vc = ggml_init(vp);
				ggml_tensor *v = ggml_view_3d(vc, t, t->ne[0], t->ne[1], n, t->nb[1], t->nb[2], (size_t)e * t->nb[2]);
				ggml_set_name(v, name.c_str());
				if (ggml_backend_view_init(v) != GGML_STATUS_SUCCESS || ggml_nbytes(v) != (size_t)n * per)
					throw std::runtime_error(std::format("{}: cannot set experts {}-{} through a view",
					                                     name, e, e + n));
				ggml_backend_tensor_set(v, bytes_at(part.offset + (size_t)e * per, (size_t)n * per), 0, (size_t)n * per);
				ggml_free(vc);
			}
		} else if (how == LoadMethod::at_once)
			ggml_backend_tensor_set(t, bytes_at(part.offset, part.nbytes), 0, part.nbytes);
		else if (how == LoadMethod::windowed)
			for (size_t o = 0; o < part.nbytes; o += load_window) {
				if (o > 0 && stopped())
					return false;
				const size_t n = std::min(load_window, part.nbytes - o);
				ggml_backend_tensor_set(t, bytes_at(part.offset + o, n), o, n);
			}
		else {	// the blocks of the dimensions above the part's: SEGMENTS or GATHERED
			const size_t per = part.nbytes / part.outer;	// a block's bytes of the part
			size_t to = 0;
			for (size_t o = 0; o < part.outer;) {
				if (o > 0 && stopped())
					return false;
				if (how == LoadMethod::segments) {
					for (auto [lo, hi] : part.ranges.segs) {
						const size_t n = span(ti.meta, part.ranges.dim, hi - lo);
						ggml_backend_tensor_set(
							t, bytes_at(ti.offset + o * part.stride + span(ti.meta, part.ranges.dim, lo), n), to, n);
						to += n;
					}
					o++;
					continue;
				}
				TensorPart some = part;
				some.outer = std::min(part.outer - o, blocks_a_window(part));
				const size_t n = some.outer * per;
				if (n > gathered.size())
					throw std::logic_error(std::format("{}: {} bytes to gather into a buffer of {}",
					                                   name, n, gathered.size()));
				gather(ti.meta, some, bytes_at(ti.offset + o * part.stride, some.outer * part.stride), gathered.data());
				ggml_backend_tensor_set(t, gathered.data(), to, n);
				to += n;
				o += some.outer;
			}
			if (to != part.nbytes)
				throw std::logic_error(std::format("{}: {} bytes of a part of {} set", name, to,
				                                   part.nbytes));
		}
		(w == where_repacked ? repacked : priv) += part.nbytes;
	}
	return true;
}

ggml_tensor *Weights::find(const std::string &name) const
{
	auto it = index.find(name);
	return it == index.end() ? nullptr : it->second;
}

ggml_tensor *Weights::get(const std::string &name) const
{
	ggml_tensor *t = find(name);
	if (!t)
		throw std::logic_error(std::format("weight {} not loaded", name));
	return t;
}

}	// namespace model
