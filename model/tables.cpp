#include "model/tables.h"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <format>
#include <stdexcept>
#include <system_error>

#include "common/numbers.h"
#include "model/gguf_model.h"

namespace model {

const char *const table_names[tab_n] = { "token_embd.weight", "per_layer_token_embd.weight" };

TableInfo table_info(const TensorIndex &index, TableId t, bool there)
{
	TableInfo ti;
	if (!there)
		return ti;
	const TensorInfo &x = index.get(table_names[t]);
	if (ggml_n_dims(x.meta) != 2)
		throw std::runtime_error(std::format(
			"{}: a table of rows has 2 dimensions, not {}", table_names[t], ggml_n_dims(x.meta)));
	if (x.meta->type != GGML_TYPE_F32 && !ggml_get_type_traits(x.meta->type)->to_float)
		throw std::runtime_error(
			std::format("{}: no conversion of {} to floats", table_names[t], ggml_type_name(x.meta->type)));
	ti.there = true;
	ti.type = x.meta->type;
	ti.n_rows = x.meta->ne[1];
	ti.row_len = static_cast<size_t>(x.meta->ne[0]);
	ti.row_bytes = ggml_row_size(ti.type, x.meta->ne[0]);
	ti.file = x.file;
	ti.offset = x.offset;
	if (ti.bytes() != x.nbytes)
		throw std::runtime_error(std::format(
			"{}: {} bytes, not {} rows of {}", table_names[t], x.nbytes, ti.n_rows, ti.row_bytes));
	return ti;
}

void row_to_float(const TableInfo &t, const void *row, float *dst)
{
	if (t.type == GGML_TYPE_F32)
		memcpy(dst, row, t.row_bytes);
	else
		ggml_get_type_traits(t.type)->to_float(row, dst, static_cast<int64_t>(t.row_len));
}

FileRows::FileRows(const std::vector<std::string> &paths_, const TableInfo tables[tab_n])
	: paths(paths_),
	  fds(paths.size(), -1)
{
	for (int t = 0; t < tab_n; t++)
		tab[t] = tables[t];
}

FileRows::~FileRows()
{
	for (int fd : fds)
		if (fd >= 0)
			close(fd);
}

void FileRows::read(TableId t, const int32_t *ids, size_t n, char *dst)
{
	const TableInfo &ti = tab[t];
	if (!ti.there)
		throw std::logic_error(std::format("FileRows: table {} is not this node's", table_names[t]));
	int &fd = fds[ti.file];
	if (fd < 0 && (fd = open(paths[ti.file].c_str(), O_RDONLY)) < 0)
		throw std::system_error(errno, std::generic_category(), std::format("cannot open {}", paths[ti.file]));
	for (size_t i = 0; i < n; i++) {
		if (ids[i] < 0 || ids[i] >= ti.n_rows)
			throw std::runtime_error(std::format("{}: row {} of {}", table_names[t], ids[i], ti.n_rows));
		const uint64_t at = ti.offset + static_cast<uint64_t>(ids[i]) * ti.row_bytes;
		char *row = dst + i * ti.row_bytes;
		for (size_t done = 0; done < ti.row_bytes;) {
			const ssize_t r = pread(fd, row + done, ti.row_bytes - done, common::narrow<off_t>(at + done));
			if (r < 0)
				throw std::system_error(
					errno, std::generic_category(), std::format("cannot read {}", paths[ti.file]));
			if (r == 0)  // the file ends before the row
				throw std::runtime_error(std::format("cannot read {}", paths[ti.file]));
			done += static_cast<size_t>(r);
		}
	}
}

StoredRows read_step_rows(FileRows &files, const TableInfo tables[tab_n], const StepRows &rows)
{
	StoredRows stored;
	size_t bytes = 0;
	for (int t = 0; t < tab_n; t++)
		if (tables[t].there) {
			bytes += rows.ids[t].size() * tables[t].row_bytes;
			stored.row_count += rows.ids[t].size();
		}
	stored.bytes.resize(bytes);
	char *at = stored.bytes.data();
	for (int t = 0; t < tab_n; t++)
		if (tables[t].there) {
			files.read(static_cast<TableId>(t), rows.ids[t].data(), rows.ids[t].size(), at);
			at += rows.ids[t].size() * tables[t].row_bytes;
		}
	return stored;
}

}  // namespace model
