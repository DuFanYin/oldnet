#include "model/run/row_reader.h"

namespace model {

template <class F> static void for_each_table(const TableInfo tables[tab_n], F &&visit)
{
	for (int id = 0; id < tab_n; id++)
		if (tables[id].there)
			visit(id, tables[id]);
}

FileRows &RowReader::files()
{
	if (!files_)
		files_ = std::make_unique<FileRows>(paths_, tables_);
	return *files_;
}

// Whether the rows read ahead are those of this step. Either way what was read for this KV cache is used up.
bool RowReader::take_read_ahead(uint64_t kv_cache, const StepRows &ids)
{
	if (!read_ahead_.is_there || read_ahead_.kv_cache != kv_cache)
		return false;
	read_ahead_.is_there = false;
	bool same = true;
	for_each_table(
		tables_, [&](int id, const TableInfo &) { same = same && read_ahead_.ids.ids[id] == ids.ids[id]; });
	return same;
}

std::optional<RowReads> RowReader::rows_for_step(uint64_t kv_cache, const StepRows &ids, ComputeDevice &device,
	const std::vector<char> *given, std::vector<float> floats[tab_n])
{
	RowReads reads;
	StoredRows read;  // now, of this node's storage
	const char *stored = nullptr;
	if (are_rows_given_) {
		size_t bytes = 0;
		for_each_table(tables_,
			[&](int id, const TableInfo &table) { bytes += ids.ids[id].size() * table.row_bytes; });
		if (!given || given->size() != bytes)
			return std::nullopt;
		stored = given->data();
	} else if (take_read_ahead(kv_cache, ids)) {
		reads.wait_ns = device.wait_for_read_ahead();
		stored = read_ahead_.stored.bytes.data();
	} else {
		device.read_storage([&] {
			read = read_step_rows(files(), tables_, ids);
			reads.count = read.row_count;
			return StorageReads{ reads.count, read.bytes.size() };
		});
		stored = read.bytes.data();
	}
	for_each_table(tables_, [&](int id, const TableInfo &table) {
		const size_t count = ids.ids[id].size();
		floats[id].resize(count * table.row_len);
		for (size_t i = 0; i < count; i++)
			row_to_float(table, stored + i * table.row_bytes, floats[id].data() + i * table.row_len);
		stored += count * table.row_bytes;
	});
	return reads;
}

bool RowReader::can_read_ahead() const
{
	bool reads_any = false;
	for_each_table(tables_, [&](int, const TableInfo &) { reads_any = true; });
	return reads_any && !are_rows_given_;
}

RowReads RowReader::read_ahead(uint64_t kv_cache, const StepRows &ids, ComputeDevice &device)
{
	read_ahead_.ids = ids;
	device.read_storage_ahead([&] {
		read_ahead_.stored = read_step_rows(files(), tables_, read_ahead_.ids);
		return StorageReads{ read_ahead_.stored.row_count, read_ahead_.stored.bytes.size() };
	});
	read_ahead_.kv_cache = kv_cache;
	read_ahead_.is_there = true;
	return { .count = read_ahead_.stored.row_count, .ahead = read_ahead_.stored.row_count };
}

}  // namespace model
