// Tests of the tables' rows from a node that holds them (runtime/node/rows.h).
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "tests/runtime/harness.h"
#include "base/clock.h"
#include "base/util.h"
#include "gguf.h"
#include "layout/node_budget.h"
#include "model/model.h"
#include "protocol/reduce.h"
#include "protocol/relay.h"
#include "runtime/endpoint.h"
#include "runtime/log.h"
#include "runtime/net.h"
#include "runtime/node/cpu_turns.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/fetch.h"
#include "runtime/node/rows.h"
#include "runtime/run_plan.h"

using namespace base;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace {

// The tables' rows across the network (rows.h), on the loopback: two made-up tables of floats in a file, the
// token embeddings' 10 rows of 4 and the PLE table's 6000 rows of 2, every float its own index in the file
struct Tables {
	RunDir dir;
	std::vector<std::string> paths;
	TableInfo tab[TAB_N];
	Tables()
	{
		const int64_t rows[TAB_N] = { 10, 6000 }, len[TAB_N] = { 4, 2 };
		uint64_t at = 0;
		for (int t = 0; t < TAB_N; t++) {
			tab[t].there = true;
			tab[t].type = GGML_TYPE_F32;
			tab[t].row_len = len[t];
			tab[t].n_rows = rows[t];
			tab[t].row_bytes = (size_t)len[t] * sizeof(float);
			tab[t].offset = at;
			at += tab[t].bytes();
		}
		std::vector<float> f(at / sizeof(float));
		for (size_t i = 0; i < f.size(); i++)
			f[i] = (float)i;
		paths = { dir.d + "/tables" };
		std::ofstream(paths[0], std::ios::binary).write((const char *)f.data(), (std::streamsize)at);
	}
	// rows of table t as stored in the file
	std::vector<char> want(TableId t, const std::vector<int32_t> &ids)
	{
		std::vector<char> v(ids.size() * tab[t].row_bytes);
		FileRows(paths, tab).read(t, ids.data(), ids.size(), v.data());
		return v;
	}
	// a node holding them, at storage's pace, on a port of its own (lives as long as the test program)
	int server(StorageSpec storage = {})
	{
		const int p = free_port();
		(new RowServer(LO, p, paths, tab, storage))->start();
		return p;
	}
};

std::vector<char> remote(RemoteRows &r, const TableInfo *tab, TableId t, const std::vector<int32_t> &ids, bool &ok)
{
	std::vector<char> v(ids.size() * tab[t].row_bytes);
	ok = r.read(t, ids.data(), ids.size(), v.data());
	return v;
}

}	// namespace

// a step's rows from a node that holds them: as its own storage would read them; the PLE's 5000 in two questions
// (ROWS_IDS_MOST), then on the connection kept
void test_rows_served()
{
	Tables T;
	RemoteRows r({ { LO, T.server() } }, T.tab, never);
	bool ok = false;
	const std::vector<int32_t> e = { 3, 0, 9, 3 };
	CHECK(remote(r, T.tab, TAB_EMBD, e, ok) == T.want(TAB_EMBD, e) && ok);
	std::vector<int32_t> p(5000);
	for (size_t i = 0; i < p.size(); i++)
		p[i] = (int32_t)((i * 7919) % 6000);
	CHECK(remote(r, T.tab, TAB_PLE, p, ok) == T.want(TAB_PLE, p) && ok);
	CHECK(remote(r, T.tab, TAB_EMBD, { 1 }, ok) == T.want(TAB_EMBD, { 1 }) && ok && !r.failed());
}

// a node that holds them gone (its port refused) or refusing (a row not in the table): the next is asked; when none
// gives them, they are not had, and from then on (failed)
void test_rows_next()
{
	Tables T;
	const int gone = free_port(), p = T.server();
	RemoteRows r({ { LO, gone }, { LO, p } }, T.tab, never);
	bool ok = false;
	CHECK(remote(r, T.tab, TAB_PLE, { 5, 6 }, ok) == T.want(TAB_PLE, { 5, 6 }) && ok);
	RemoteRows none({ { LO, gone }, { LO, p } }, T.tab, never);
	const uint64_t t0 = now_ns();
	remote(none, T.tab, TAB_EMBD, { 10 }, ok);	// one past the table's rows: refused by p
	CHECK(!ok && none.failed() && since(t0) < 2);
	remote(none, T.tab, TAB_EMBD, { 1 }, ok);
	CHECK(!ok);
}

// a node that holds them and does not answer (its port listens, nothing reads it: a node stopped): the next is
// asked after ROWS_WAIT_MS; give_up ends the wait
void test_rows_silent()
{
	Tables T;
	const int silent = free_port();
	const int lfd = listen_on(LO, silent);
	RemoteRows r({ { LO, silent }, { LO, T.server() } }, T.tab, never);
	bool ok = false;
	uint64_t t0 = now_ns();
	CHECK(remote(r, T.tab, TAB_EMBD, { 2 }, ok) == T.want(TAB_EMBD, { 2 }) && ok);
	CHECK(since(t0) >= ROWS_WAIT_MS / 1e3 - 0.05 && since(t0) < ROWS_WAIT_MS / 1e3 + 2);
	std::atomic<bool> stop{ false };
	RemoteRows s({ { LO, silent } }, T.tab, [&] { return stop.load(); });
	std::thread th([&] {
		sleep_ns(300000000);
		stop = true;
	});
	t0 = now_ns();
	remote(s, T.tab, TAB_EMBD, { 2 }, ok);
	th.join();
	CHECK(!ok && since(t0) >= 0.29 && since(t0) < 1);
	close(lfd);
}

// the answer waits for the storage of the node that gives it: a read a row, its latency and its bytes at its rate
void test_rows_storage()
{
	Tables T;
	RemoteRows r({ { LO, T.server(StorageSpec{ 0, 20 }) } }, T.tab, never);
	bool ok = false;
	const uint64_t t0 = now_ns();
	CHECK(remote(r, T.tab, TAB_PLE, { 1, 2, 3, 4, 5 }, ok) == T.want(TAB_PLE, { 1, 2, 3, 4, 5 }) && ok);
	CHECK(since(t0) >= 0.099 && since(t0) < 1);
}
