// The tables a step reads a few rows of: the token embeddings (a row a
// token, on the node with layer 0) and the PLE n-gram table (ple_heads rows a token, on the node with the
// PLE layer; 11 GiB). They are not weights a node holds: the rows a step reads are known before it
// computes (step_rows), are read from a RowSource as they are stored, and made the floats get_rows would
// make of them (row_to_float: the type's to_float, the function ggml's get_rows uses: the same bits).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ggml.h"

struct GgufModel;
struct Hparams;

enum TableId { TAB_EMBD, TAB_PLE, TAB_N };
extern const char *const TABLE_NAMES[TAB_N];	// their tensors in the model's files

struct TableInfo {
	bool there = false;		// this node reads it
	ggml_type type = GGML_TYPE_F32;
	int64_t row_len = 0, n_rows = 0;	// floats a row, rows
	size_t row_bytes = 0;
	int file = 0;			// of the model's files
	uint64_t offset = 0;		// the first row's
	uint64_t bytes() const { return (uint64_t)row_bytes * n_rows; }
};

// table t of the model, if this node reads it (there false otherwise)
TableInfo table_info(const GgufModel &g, TableId t, bool there);

// a row's bytes as floats (row_len of them), as get_rows makes them
void row_to_float(const TableInfo &t, const void *row, float *dst);

// The rows each table is read at in a step of T tokens, the tokens just appended to toks: the tokens
// for the embeddings, their n-grams for the PLE table (ple_rows, graph.h)
struct StepRows {
	std::vector<int32_t> ids[TAB_N];
};
void step_rows(const Hparams &hp, const TableInfo tables[TAB_N], const std::vector<int32_t> &toks, int T,
	       StepRows &out);

struct RowSource {
	virtual ~RowSource() = default;
	// n rows of table t at ids as stored (row_bytes each) into dst; false: they could not be had
	virtual bool read(TableId t, const int32_t *ids, size_t n, char *dst) = 0;
	// read may wait on others: the step lets the CPU go meanwhile (Runner::away)
	virtual bool waits() const { return false; }
};

// Rows read from the model's files (pread, a read a row): model-check, and a node whose storage holds the
// tables (the model's files stand for it)
struct FileRows : RowSource {
	FileRows(const std::vector<std::string> &paths, const TableInfo tables[TAB_N]);
	~FileRows() override;
	bool read(TableId t, const int32_t *ids, size_t n, char *dst) override;

private:
	std::vector<std::string> paths;
	std::vector<int> fds;
	TableInfo tab[TAB_N];
};
