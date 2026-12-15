// The rows of the tables a step reads (model/tables.h), as a Runner reads them for its steps (RowReader).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "model/graph/inputs.h"
#include "model/tables.h"

namespace model {

struct CpuPad;

// A Runner's table rows: a step's, as floats, and the next step's read ahead of it. They come from source (the
// owner's, if it sets one: it outlives the reader), else from the model's own files (FileRows, made when first wanted).
// From this node's storage (a source that does not wait) a read is charged as the device's storage's
// (CpuPad::storage), its CPU not padded; from one that waits on others the step lets the CPU go meanwhile (let_go:
// Runner's, returning what the read returns). The next step's rows (a prompt's next chunk, StepInput::next) are read
// once this step's are, from this node's storage alone, on the device's storage while the step computes
// (CpuPad::storage_ahead): the state whose next step they are for takes them if they are its rows, once the storage
// has them, and reads its own if not; another state's steps leave them (decode steps of other requests between a
// prompt's chunks), but one that reads ahead itself, which takes their place. One at a time: a node has one prompt's
// chunks under way at a time (prompts_at_once 1), so one is all it holds (model/cost/budget.h, scratch_bytes).
struct RowReader {
	RowSource *source = nullptr;

	RowReader(const std::vector<std::string> &paths, const TableInfo tables[TAB_N]) : paths(paths), tables(tables) {}
	// the rows of state's step (its SequenceState::id) at ids, as floats: rows[t] of each table there. False: they could not
	// be had
	bool step(uint64_t state, const StepRows &ids, CpuPad &pad, const std::function<bool(const std::function<bool()> &)> &let_go,
		  std::vector<float> rows[TAB_N]);
	bool reads_ahead();	// the next step's rows are read ahead: it reads tables, and not from others
	// the rows of state's next step at ids, read now
	void ahead(uint64_t state, const StepRows &ids, CpuPad &pad);

private:
	const std::vector<std::string> &paths;
	const TableInfo *tables;
	std::unique_ptr<FileRows> files;
	RowSource &src();
	std::vector<char> raw;	// a step's rows of one table as stored, read now: kept from step to step (its capacity)
	// what was read ahead: for which state, its ids, its bytes as stored, and when the device's storage has them
	struct RowsAhead {
		bool got = false;
		uint64_t state = 0;
		StepRows ids;
		std::vector<char> raw[TAB_N];
		uint64_t ready = 0;
	} ah;
};

}	// namespace model
