// Tests of the rows a step reads of the tables (model/step/inputs.h).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <vector>

#include "tests/model/harness.h"
#include "base/clock.h"
#include "device/pad.h"
#include "ggml-cpu.h"
#include "layout/layer_costs.h"
#include "model/run/graph_cache.h"
#include "model/run/runner.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/stage_plan.h"
#include "model/tables.h"

using namespace base;
using namespace model;

// PLE n-grams of up to 3 tokens, 2 heads each of 2- and 3-grams, token 2 the end of a text
static Hparams ple_hparams()
{
	Hparams hp{};
	hp.ple_ngram = 3;
	hp.ple_per_gram = 2;
	hp.ple_heads = 4;
	hp.ple_eos = 2;
	hp.ple_mult = { 3, 5, 9 };
	hp.ple_off = { 0, 10, 20, 30 };
	hp.ple_vocab = { 7, 5, 11, 13 };
	return hp;
}

// A token's rows: its n-gram with the tokens before it, cut at the text's start and at an end of text
// before it (the rest of the n-gram taken as ends of text), the products xor-ed, per head modulo its
// vocabulary plus its offset. Worked by hand.
void test_ple_rows()
{
	const Hparams hp = ple_hparams();
	const std::vector<int32_t> toks = { 4, 5, 2, 9 };
	const std::vector<int32_t> want = {
		6, 11, 29, 37,	// 4 (2, 2): 12 ^ 10 = 6; 6 ^ 18 = 20
		6, 12, 29, 39,	// 5, 4 (2): 15 ^ 20 = 27; 27 ^ 18 = 9
		3, 11, 24, 37,	// 2, 5, 4: 6 ^ 25 = 31; 31 ^ 36 = 59
		3, 12, 23, 33,	// 9 (2, 2), cut at the 2 before it: 27 ^ 10 = 17; 17 ^ 18 = 3
	};
	std::vector<int32_t> rows;
	ple_rows(hp, toks, 4, rows);
	CHECK(rows == want);
	// a step of the last two tokens: their n-grams reach back into the tokens before the step
	ple_rows(hp, toks, 2, rows);
	CHECK(rows == std::vector<int32_t>(want.begin() + 8, want.end()));
}

// The rows each table is read at: the step's tokens for the embeddings, their n-grams for the PLE table,
// only for the tables this node reads
void test_step_rows()
{
	const Hparams hp = ple_hparams();
	const std::vector<int32_t> toks = { 4, 5, 2, 9 };
	TableInfo tables[TAB_N];
	tables[TAB_EMBD].there = tables[TAB_PLE].there = true;
	StepRows r;
	step_rows(hp, tables, toks, 3, r);
	std::vector<int32_t> ple;
	ple_rows(hp, toks, 3, ple);
	CHECK(r.ids[TAB_EMBD] == std::vector<int32_t>({ 5, 2, 9 }));
	CHECK(r.ids[TAB_PLE] == ple && ple.size() == 12);
	tables[TAB_PLE].there = false;
	step_rows(hp, tables, toks, 1, r);
	CHECK(r.ids[TAB_EMBD] == std::vector<int32_t>({ 9 }) && r.ids[TAB_PLE].empty());
	tables[TAB_EMBD].there = false;
	tables[TAB_PLE].there = true;
	step_rows(hp, tables, toks, 1, r);
	ple_rows(hp, toks, 1, ple);
	CHECK(r.ids[TAB_EMBD].empty() && r.ids[TAB_PLE] == ple);
}
