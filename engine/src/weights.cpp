#include "weights.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "util.h"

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

// read bytes of a shard, then drop them from the page cache: the copy in memory is what
// counts, a real node would not keep a second one in a disk cache
static void read_bytes(const GgufModel &m, int shard, size_t offset, size_t n, std::vector<char> &tmp,
		       std::vector<int> &fds)
{
	int &fd = fds[shard];
	if (fd < 0 && (fd = open(m.paths[shard].c_str(), O_RDONLY)) < 0)
		die("cannot open %s", m.paths[shard].c_str());
	tmp.resize(n);
	for (size_t done = 0; done < n;) {
		ssize_t r = pread(fd, tmp.data() + done, n - done, offset + done);
		if (r <= 0)
			die("cannot read %s", m.paths[shard].c_str());
		done += r;
	}
	posix_fadvise(fd, offset, n, POSIX_FADV_DONTNEED);
}

// where a wanted tensor's bytes are in its shard: the whole tensor, or a range of its rows
struct Slice {
	size_t offset, nbytes;
	int64_t lo, hi;		// rows, or 0, -1: all
};

static Slice slice_of(const std::string &name, const TensorInfo &ti, const WeightSpec &spec)
{
	auto [lo, hi] = spec.rows ? spec.rows(name) : std::make_pair<int64_t, int64_t>(0, -1);
	if (hi < 0 || (lo == 0 && hi == ti.meta->ne[1]))
		return { ti.offset, ti.nbytes, 0, -1 };
	if (ggml_n_dims(ti.meta) != 2 || lo < 0 || hi > ti.meta->ne[1] || lo >= hi)
		die("%s: rows %lld-%lld of a [%lld, %lld] tensor", name.c_str(), (long long)lo, (long long)hi,
		    (long long)ti.meta->ne[0], (long long)ti.meta->ne[1]);
	return { ti.offset + lo * ti.meta->nb[1], (size_t)(hi - lo) * ti.meta->nb[1], lo, hi };
}

void Weights::load(const GgufModel &m, const WeightSpec &spec)
{
	enum Where { MAPPED, PRIVATE, REPACKED };
	ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
	ggml_backend_buffer_type_t repack = dev ? cpu_repack_buft(dev) : nullptr;

	std::vector<std::pair<std::string, Where>> plan;
	size_t n[3] = { 0, 0, 0 };
	std::vector<bool> shard_mapped(m.paths.size(), false);
	for (const auto &[name, t] : m.tensors) {
		if (!spec.want(name))
			continue;
		Where w = (spec.lazy(name) || !spec.private_mem) ? MAPPED : PRIVATE;
		// a range of rows stays in the plain layout: repacking interleaves rows in groups
		if (!spec.lazy(name) && repack && spec.repackable(name) && slice_of(name, t, spec).hi < 0 &&
		    repack_supported(dev, repack, t.meta, spec.is_id(name), spec.n_used))
			w = REPACKED;
		plan.push_back({ name, w });
		n[w]++;
		if (w == MAPPED)
			shard_mapped[t.shard] = true;
	}

	maps.assign(m.paths.size(), nullptr);
	map_sizes.assign(m.paths.size(), 0);
	map_bufs.assign(m.paths.size(), nullptr);
	for (size_t s = 0; s < m.paths.size(); s++) {
		if (!shard_mapped[s])
			continue;
		int fd = open(m.paths[s].c_str(), O_RDONLY);
		struct stat st;
		if (fd < 0 || fstat(fd, &st) != 0)
			die("cannot open %s", m.paths[s].c_str());
		void *p = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
		close(fd);
		if (p == MAP_FAILED)
			die("cannot map %s", m.paths[s].c_str());
		maps[s] = p;
		map_sizes[s] = st.st_size;
		map_bufs[s] = ggml_backend_cpu_buffer_from_ptr(p, st.st_size);
	}

	ggml_context *ctx[3] = { ctx_map = meta_ctx(n[MAPPED]), ctx_priv = meta_ctx(n[PRIVATE]),
				 ctx_repack = meta_ctx(n[REPACKED]) };
	for (const auto &[name, w] : plan) {
		const TensorInfo &ti = m.tensors.at(name);
		const Slice sl = slice_of(name, ti, spec);
		ggml_tensor *t = sl.hi < 0 ? ggml_dup_tensor(ctx[w], ti.meta)
					   : ggml_new_tensor_2d(ctx[w], ti.meta->type, ti.meta->ne[0], sl.hi - sl.lo);
		ggml_set_name(t, name.c_str());
		index[name] = t;
		bytes += sl.nbytes;
		if (w == MAPPED) {
			if (ggml_backend_tensor_alloc(map_bufs[ti.shard], t, (char *)maps[ti.shard] + sl.offset) !=
			    GGML_STATUS_SUCCESS)
				die("cannot place %s", name.c_str());
			mapped += sl.nbytes;
		}
	}
	if (n[PRIVATE] && !(buf_priv = ggml_backend_alloc_ctx_tensors_from_buft(ctx_priv, ggml_backend_cpu_buffer_type())))
		die("cannot allocate %zu private tensors", n[PRIVATE]);
	if (n[REPACKED] && !(buf_repack = ggml_backend_alloc_ctx_tensors_from_buft(ctx_repack, repack)))
		die("cannot allocate the CPU_REPACK buffer");

	// fill the private and repacked tensors (repacking happens as the data is set)
	std::vector<char> tmp;
	std::vector<int> fds(m.paths.size(), -1);
	for (const auto &[name, w] : plan) {
		if (w == MAPPED)
			continue;
		const TensorInfo &ti = m.tensors.at(name);
		const Slice sl = slice_of(name, ti, spec);
		if (maps[ti.shard] && !spec.private_mem)	// mmap mode: straight from the mapping
			ggml_backend_tensor_set(index[name], (char *)maps[ti.shard] + sl.offset, 0, sl.nbytes);
		else {
			read_bytes(m, ti.shard, sl.offset, sl.nbytes, tmp, fds);
			ggml_backend_tensor_set(index[name], tmp.data(), 0, sl.nbytes);
		}
		(w == REPACKED ? repacked : priv) += sl.nbytes;
	}
	for (int fd : fds)
		if (fd >= 0)
			close(fd);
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
		die("weight %s not loaded", name.c_str());
	return t;
}
