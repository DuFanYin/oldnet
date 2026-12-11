#include "model/tables.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstring>

#include "model/graph.h"
#include "model/model.h"
#include "model/util.h"

const char *const TABLE_NAMES[TAB_N] = { "token_embd.weight", "per_layer_token_embd.weight" };

TableInfo table_info(const GgufModel &g, TableId t, bool there)
{
	TableInfo ti;
	if (!there)
		return ti;
	const TensorInfo &x = g.get(TABLE_NAMES[t]);
	if (ggml_n_dims(x.meta) != 2)
		die("%s: a table of rows has 2 dimensions, not %d", TABLE_NAMES[t], ggml_n_dims(x.meta));
	if (x.meta->type != GGML_TYPE_F32 && !ggml_get_type_traits(x.meta->type)->to_float)
		die("%s: no conversion of %s to floats", TABLE_NAMES[t], ggml_type_name(x.meta->type));
	ti.there = true;
	ti.type = x.meta->type;
	ti.row_len = x.meta->ne[0];
	ti.n_rows = x.meta->ne[1];
	ti.row_bytes = ggml_row_size(ti.type, ti.row_len);
	ti.file = x.file;
	ti.offset = x.offset;
	if (ti.bytes() != x.nbytes)
		die("%s: %llu bytes, not %lld rows of %zu", TABLE_NAMES[t], (unsigned long long)x.nbytes, (long long)ti.n_rows,
		    ti.row_bytes);
	return ti;
}

void row_to_float(const TableInfo &t, const void *row, float *dst)
{
	if (t.type == GGML_TYPE_F32)
		memcpy(dst, row, t.row_bytes);
	else
		ggml_get_type_traits(t.type)->to_float(row, dst, t.row_len);
}

void step_rows(const Hparams &hp, const TableInfo tables[TAB_N], const std::vector<int32_t> &toks, int T,
	       StepRows &out)
{
	for (auto &v : out.ids)
		v.clear();
	if (tables[TAB_EMBD].there)
		out.ids[TAB_EMBD].assign(toks.end() - T, toks.end());
	if (tables[TAB_PLE].there)
		ple_rows(hp, toks, T, out.ids[TAB_PLE]);
}

FileRows::FileRows(const std::vector<std::string> &paths_, const TableInfo tables[TAB_N])
	: paths(paths_), fds(paths_.size(), -1)
{
	for (int t = 0; t < TAB_N; t++)
		tab[t] = tables[t];
}

FileRows::~FileRows()
{
	for (int fd : fds)
		if (fd >= 0)
			close(fd);
}

bool FileRows::read(TableId t, const int32_t *ids, size_t n, float *dst)
{
	const TableInfo &ti = tab[t];
	if (!ti.there)
		die("FileRows: table %s is not this node's", TABLE_NAMES[t]);
	int &fd = fds[ti.file];
	if (fd < 0 && (fd = open(paths[ti.file].c_str(), O_RDONLY)) < 0)
		die("cannot open %s", paths[ti.file].c_str());
	buf.resize(ti.row_bytes);
	for (size_t i = 0; i < n; i++) {
		if (ids[i] < 0 || ids[i] >= ti.n_rows)
			die("%s: row %d of %lld", TABLE_NAMES[t], ids[i], (long long)ti.n_rows);
		const uint64_t at = ti.offset + (uint64_t)ids[i] * ti.row_bytes;
		for (size_t done = 0; done < ti.row_bytes;) {
			const ssize_t r = pread(fd, buf.data() + done, ti.row_bytes - done, (off_t)(at + done));
			if (r <= 0)
				die("cannot read %s", paths[ti.file].c_str());
			done += (size_t)r;
		}
		row_to_float(ti, buf.data(), dst + i * ti.row_len);
	}
	return true;
}
