#include "model/run/row_reader.h"

namespace model {

FileRows &RowReader::file_rows()
{
	if (!files)
		files = std::make_unique<FileRows>(paths, tables);
	return *files;
}

uint64_t RowReader::rows_of(const StepRows &ids) const
{
	uint64_t n = 0;
	for (int t = 0; t < tab_n; t++)
		n += tables[t].there ? ids.ids[t].size() : 0;
	return n;
}

bool RowReader::step(uint64_t kv_cache, const StepRows &ids, ComputeDevice &device, const std::vector<char> *given_rows,
	std::vector<float> rows[tab_n], RowReads &reads)
{
	const char *at = nullptr;
	if (given) {
		size_t bytes = 0;
		for (int t = 0; t < tab_n; t++)
			bytes += tables[t].there ? ids.ids[t].size() * tables[t].row_bytes : 0;
		if (!given_rows || given_rows->size() != bytes)
			return false;
		at = given_rows->data();
	} else {
		bool have = ah.got && ah.kv_cache == kv_cache;
		for (int t = 0; t < tab_n && have; t++)
			have = !tables[t].there || ah.ids.ids[t] == ids.ids[t];
		if (ah.kv_cache == kv_cache)
			ah.got = false;  // this KV cache's: taken, or not its step's rows
		if (have)
			reads.wait_ns += device.wait_for_read_ahead();
		else
			device.read_storage([&] {
				read_step_rows(file_rows(), tables, ids, raw);
				reads.count += rows_of(ids);
				return StorageReads{ rows_of(ids), raw.size() };
			});
		at = have ? ah.raw.data() : raw.data();
	}
	for (int t = 0; t < tab_n; t++) {
		const TableInfo &ti = tables[t];
		if (!ti.there)
			continue;
		const size_t n = ids.ids[t].size();
		rows[t].resize(n * ti.row_len);
		for (size_t i = 0; i < n; i++)
			row_to_float(ti, at + i * ti.row_bytes, rows[t].data() + i * ti.row_len);
		at += n * ti.row_bytes;
	}
	return true;
}

bool RowReader::reads_ahead() const
{
	bool any = false;
	for (int t = 0; t < tab_n; t++)
		any = any || tables[t].there;
	return any && !given;
}

void RowReader::ahead(uint64_t kv_cache, const StepRows &ids, ComputeDevice &device, RowReads &reads)
{
	ah.ids = ids;
	device.read_storage_ahead([&] {
		read_step_rows(file_rows(), tables, ah.ids, ah.raw);
		reads.count += rows_of(ah.ids);
		reads.ahead += rows_of(ah.ids);
		return StorageReads{ rows_of(ah.ids), ah.raw.size() };
	});
	ah.kv_cache = kv_cache;
	ah.got = true;
}

}  // namespace model
