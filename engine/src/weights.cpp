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

// read a tensor's bytes from its shard, then drop them from the page cache: the copy in memory
// is what counts, a real node would not keep a second one in a disk cache
static void read_tensor(const GgufModel &m, const TensorInfo &ti, std::vector<char> &tmp, std::vector<int> &fds)
{
	int &fd = fds[ti.shard];
	if (fd < 0 && (fd = open(m.paths[ti.shard].c_str(), O_RDONLY)) < 0)
		die("cannot open %s", m.paths[ti.shard].c_str());
	tmp.resize(ti.nbytes);
	for (size_t done = 0; done < ti.nbytes;) {
		ssize_t r = pread(fd, tmp.data() + done, ti.nbytes - done, ti.offset + done);
		if (r <= 0)
			die("cannot read %s", m.paths[ti.shard].c_str());
		done += r;
	}
	posix_fadvise(fd, ti.offset, ti.nbytes, POSIX_FADV_DONTNEED);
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
		if (!spec.lazy(name) && repack && spec.repackable(name) &&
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
		ggml_tensor *t = ggml_dup_tensor(ctx[w], ti.meta);
		ggml_set_name(t, name.c_str());
		index[name] = t;
		bytes += ti.nbytes;
		if (w == MAPPED) {
			if (ggml_backend_tensor_alloc(map_bufs[ti.shard], t, (char *)maps[ti.shard] + ti.offset) !=
			    GGML_STATUS_SUCCESS)
				die("cannot place %s", name.c_str());
			mapped += ti.nbytes;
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
		if (maps[ti.shard] && !spec.private_mem)	// mmap mode: straight from the mapping
			ggml_backend_tensor_set(index[name], (char *)maps[ti.shard] + ti.offset, 0, ti.nbytes);
		else {
			read_tensor(m, ti, tmp, fds);
			ggml_backend_tensor_set(index[name], tmp.data(), 0, ti.nbytes);
		}
		(w == REPACKED ? repacked : priv) += ti.nbytes;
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
