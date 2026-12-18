#include "model/run/row_reader.h"

#include "device/clock.h"
#include "model/run/pad.h"

using namespace device;

namespace model {

RowSource &RowReader::src()
{
	if (source)
		return *source;
	if (!files)
		files = std::make_unique<FileRows>(paths, tables);
	return *files;
}

bool RowReader::step(uint64_t kv_cache, const StepRows &ids, CpuPad &pad,
		     const std::function<bool(const std::function<bool()> &)> &let_go, std::vector<float> rows[tab_n])
{
	RowSource &from = src();
	bool have = ah.got && ah.kv_cache == kv_cache;
	for (int t = 0; t < tab_n && have; t++)
		have = !tables[t].there || ah.ids.ids[t] == ids.ids[t];
	if (ah.kv_cache == kv_cache)
		ah.got = false;	// this KV cache's: taken, or not its step's rows
	if (have) {
		pad.point();
		pad.wait_storage(ah.ready);
	}
	for (int t = 0; t < tab_n; t++) {
		const TableInfo &ti = tables[t];
		if (!ti.there)
			continue;
		const size_t n = ids.ids[t].size();
		if (!have) {
			raw.resize(n * ti.row_bytes);
			auto read = [&] { return from.read((TableId)t, ids.ids[t].data(), n, raw.data()); };
			if (from.waits()) {
				if (!let_go(read))
					return false;
			} else {
				pad.point();
				const uint64_t w0 = device_ns();
				const bool got = read();
				pad.storage(n, raw.size(), device_ns() - w0);
				if (!got)
					return false;
			}
		}
		const char *bytes = have ? ah.raw[t].data() : raw.data();
		rows[t].resize(n * ti.row_len);
		for (size_t i = 0; i < n; i++)
			row_to_float(ti, bytes + i * ti.row_bytes, rows[t].data() + i * ti.row_len);
	}
	return true;
}

bool RowReader::reads_ahead()
{
	bool any = false;
	for (int t = 0; t < tab_n; t++)
		any = any || tables[t].there;
	return any && !src().waits();
}

void RowReader::ahead(uint64_t kv_cache, const StepRows &ids, CpuPad &pad)
{
	ah.ids = ids;
	pad.point();
	const uint64_t w0 = device_ns();
	bool got = true;
	uint64_t ops = 0, size = 0;
	for (int t = 0; t < tab_n; t++) {
		const TableInfo &ti = tables[t];
		if (!ti.there)
			continue;
		const size_t n = ah.ids.ids[t].size();
		ah.raw[t].resize(n * ti.row_bytes);
		got = got && src().read((TableId)t, ah.ids.ids[t].data(), n, ah.raw[t].data());
		ops += n;
		size += ah.raw[t].size();
	}
	ah.ready = pad.storage_ahead(ops, size, device_ns() - w0);
	ah.kv_cache = kv_cache;
	ah.got = got;	// if not, the next step reads its own
}

}	// namespace model
