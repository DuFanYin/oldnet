// The rows of the tables a step reads (model/tables.h), as a Runner reads them for its steps (RowReader).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "model/step/inputs.h"
#include "model/tables.h"

namespace model {

struct CpuPad;

// A Runner's table rows: a step's, as floats, and the next step's read ahead of it. They come from source (the
// owner's, if it sets one: it outlives the reader), else from the model's own files (FileRows, made when first wanted).
// From this node's storage a read is charged as the device's storage's (CpuPad::storage); from a source that waits on
// others the step lets the CPU go meanwhile (let_go). The next step's rows (StepInput::next) are read once this step's
// are, from this node's storage alone, while the step computes (CpuPad::storage_ahead); the KV cache whose next step
// they are for takes them if they are its rows. One read ahead at a time.
struct RowReader {
	RowSource *source = nullptr;

	RowReader(const std::vector<std::string> &paths, const TableInfo tables[tab_n]) : paths(paths), tables(tables) {}
	// the rows of state's step (its KvCache::id) at ids, as floats: rows[t] of each table there. False: they could not
	// be had
	bool step(uint64_t kv_cache, const StepRows &ids, CpuPad &pad, const std::function<bool(const std::function<bool()> &)> &let_go,
		  std::vector<float> rows[tab_n]);
	bool reads_ahead();	// the next step's rows are read ahead: it reads tables, and not from others
	// the rows of state's next step at ids, read now
	void ahead(uint64_t kv_cache, const StepRows &ids, CpuPad &pad);

private:
	const std::vector<std::string> &paths;
	const TableInfo *tables;
	std::unique_ptr<FileRows> files;
	RowSource &src();
	std::vector<char> raw;	// a step's rows of one table as stored, read now: kept from step to step (its capacity)
	// what was read ahead: for which state, its ids, its bytes as stored, and when the device's storage has them
	struct RowsAhead {
		bool got = false;
		uint64_t kv_cache = 0;
		StepRows ids;
		std::vector<char> raw[tab_n];
		uint64_t ready = 0;
	} ah;
};

}	// namespace model
