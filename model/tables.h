// The tables a step reads a few rows of: the token embeddings (a row a token, on the node with layer 0) and the PLE
// n-gram table (ple_heads rows a token, on the node with the PLE layer). They stay in the storage. Which rows a step
// reads is known before it computes (step_rows, model/step/inputs.h): they are read as they are stored, by this node or
// by one that holds the tables for it, and made into the same floats as ggml's get_rows makes (row_to_float).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/indexed_vector.h"
#include "ggml.h"

namespace model {

struct TensorIndex;

enum TableId { tab_embd, tab_ple, tab_n };
extern const char *const table_names[tab_n];  // their tensors in the model's files

struct TableInfo {
	bool there = false;  // this node reads it
	ggml_type type = GGML_TYPE_F32;
	int64_t n_rows = 0;
	size_t row_len = 0, row_bytes = 0;  // a row's floats, and its bytes as it is stored
	int file = 0;                       // of the model's files
	uint64_t offset = 0;                // the first row's
	uint64_t bytes() const { return row_bytes * static_cast<uint64_t>(n_rows); }
};

// Table t of the model, with `there` set. Throws if the model has no such table, or not one of rows that can be read as
// floats.
TableInfo table_info(const TensorIndex &index, TableId t);

// a row's bytes as floats (row_len of them), as get_rows makes them
void row_to_float(const TableInfo &t, const void *row, float *dst);

// Rows read from the model's files, a read a row, on a node whose storage holds the tables.
class FileRows {
public:
	FileRows(const std::vector<std::string> &paths, const TableInfo tables[tab_n]);
	~FileRows();
	FileRows(const FileRows &) = delete;
	FileRows &operator=(const FileRows &) = delete;
	// n rows of table t at ids as stored (row_bytes each) into dst; a row not in the table, or a file not read,
	// throws
	void read(TableId t, const int32_t *ids, size_t n, char *dst);

private:
	common::IndexedVector<std::string> paths_;
	common::IndexedVector<int> fds_;
	TableInfo tables_[tab_n];
};

// The rows that a step reads of each table (of one that is not there: none).
struct StepRows {
	std::vector<int32_t> ids[tab_n];
};
// A step's rows as they are stored, in one buffer: of each table there, in the tables' order, its rows at
// StepRows::ids one after another (row_bytes each). What a node that holds the tables gives one that does not.
struct StoredRows {
	std::vector<char> bytes;
	uint64_t row_count = 0;
};
// Read from the model's files (FileRows::read: a bad row throws).
StoredRows read_step_rows(FileRows &files, const TableInfo tables[tab_n], const StepRows &rows);

}  // namespace model
