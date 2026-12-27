// The rows of the tables a step reads (model/tables.h), as a Runner reads them for its steps (RowReader).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "device/shared_device.h"
#include "model/step/inputs.h"
#include "model/tables.h"

namespace model {

struct CpuPad;

// A Runner's table rows: a step's, as floats, and the next step's read ahead of it. On a node that holds the tables
// they are read from its storage (the model's files stand for it: FileRows, made when first wanted), a read charged as
// the device's storage's (CpuPad::storage). On one that does not (given) each step's come with it (StepInput::rows, had
// of a node that does: read_step_rows), and none is read here. The next step's rows (StepInput::next) are read once
// this step's are, while the step computes (CpuPad::storage_ahead); the KV cache whose next step they are for takes
// them if they are its rows. One read ahead at a time.
struct RowReader {
	bool given = false;  // the rows come with each step: this node does not hold the tables

	RowReader(const std::vector<std::string> &paths, const TableInfo tables[tab_n])
		: paths(paths),
		  tables(tables)
	{
	}
	// the rows of state's step (its KvCache::id) at ids, as floats: rows[t] of each table there; of its given rows
	// (given: read_step_rows's bytes), else read. False: the given rows are not of the step's bytes
	bool step(uint64_t kv_cache, const StepRows &ids, CpuPad &pad, const std::vector<char> *given_rows,
		std::vector<float> rows[tab_n]);
	bool reads_ahead() const;  // the next step's rows are read ahead: it reads tables, of its own storage
	// the rows of state's next step at ids, read now
	void ahead(uint64_t kv_cache, const StepRows &ids, CpuPad &pad);

private:
	const std::vector<std::string> &paths;
	const TableInfo *tables;
	std::unique_ptr<FileRows> files;
	FileRows &file_rows();
	std::vector<char> raw;  // a step's rows as stored, read now: kept from step to step (its capacity)
	// what was read ahead: for which state, its ids, its bytes as stored, and when the device's storage has them
	struct RowsAhead {
		bool got = false;
		uint64_t kv_cache = 0;
		StepRows ids;
		std::vector<char> raw;
		std::shared_ptr<device::SharedDevice::StorageEnd> ready;
	} ah;
	uint64_t rows_of(const StepRows &ids) const;  // how many rows ids are, of the tables there
};

}  // namespace model
