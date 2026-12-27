// Reads the rows of the tables that a step needs (model/tables.h).
#pragma once
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "model/run/compute_device.h"
#include "model/step/inputs.h"
#include "model/tables.h"

namespace model {

// Of the tables that are there.
uint64_t count_rows(const TableInfo tables[tab_n], const StepRows &rows);

// What it took: reads of the storage, how many of them were for the next step, and the device's wait for a read ahead.
struct RowReads {
	uint64_t count = 0, ahead = 0, wait_ns = 0;
};

// If this node holds the tables, the rows are read from its storage, for which the model's files stand. If not
// (are_rows_given), they come with each step (StepInput::table_rows), from a node that does.
//
// The rows of a request's next step are read while this one computes, if its tokens are known. One such read is kept at
// a time. It is taken if the next step of that request needs just those rows.
class RowReader {
public:
	RowReader(const std::vector<std::string> &paths, const TableInfo tables[tab_n], bool are_rows_given)
		: paths_(paths),
		  tables_(tables),
		  are_rows_given_(are_rows_given)
	{
	}
	bool are_rows_given() const { return are_rows_given_; }

	// The rows `ids` of the KV cache's step, as floats: floats[t] of table t. given: the bytes that came with the
	// step, as read_step_rows makes them. Nothing: they are not as many as the step needs.
	std::optional<RowReads> rows_for_step(uint64_t kv_cache, const StepRows &ids, ComputeDevice &device,
		const std::vector<char> *given, std::vector<float> floats[tab_n]);

	bool can_read_ahead() const;
	// Reads the rows of the KV cache's next step now.
	RowReads read_ahead(uint64_t kv_cache, const StepRows &ids, ComputeDevice &device);

private:
	FileRows &files();
	bool take_read_ahead(uint64_t kv_cache, const StepRows &ids);

	const std::vector<std::string> &paths_;
	const TableInfo *tables_;
	const bool are_rows_given_;
	std::unique_ptr<FileRows> files_;
	std::vector<char> stored_;  // as they are stored; kept for its capacity
	struct ReadAhead {
		bool is_there = false;
		uint64_t kv_cache = 0;  // whose next step it is for
		StepRows ids;
		std::vector<char> stored;
	} read_ahead_;
};

}  // namespace model
