// Unit tests of the runtime's parts that need no model: fetching a shard from a shard server
// (fetch.h) and the tables' rows from a node that holds them (rows.h), on this host's loopback, a node's storage of checkpoints (disk_storage.h), the plan file
// (run_plan.h), an all-reduce's sum and the CPU's turns (model/model.h, cpu_turns.h), the protocol's network
// (endpoint.h, loop.h) on the loopback; and that what a node does as it loads a shard stops when it is asked
// to end (a fetch, a checkpoint read back, the weights read: from a GGUF made here).
//
//   runtime-tests        every test; a line per test, and "N failed" at the end (exit 1 if any)
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "base/clock.h"
#include "protocol/reduce.h"
#include "base/util.h"
#include "gguf.h"
#include "model/model.h"
#include "protocol/relay.h"
#include "runtime/endpoint.h"
#include "runtime/net.h"
#include "layout/node_budget.h"
#include "runtime/node/fetch.h"
#include "runtime/log.h"
#include "runtime/run_plan.h"
#include "runtime/node/rows.h"
#include "runtime/node/disk_storage.h"
#include "runtime/node/cpu_turns.h"

using namespace base;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace {

int failed = 0;

#define CHECK(c)                                                              \
	do {                                                                  \
		if (!(c)) {                                                   \
			printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
			failed++;                                             \
			return;                                               \
		}                                                             \
	} while (0)

const std::string LO = "127.0.0.1";
auto never = [] { return false; };

// A port of the loopback that the system gives this program and no other while it runs, so that two
// runtime-tests at once do not collide: a TCP socket bound to port 0, the port read back, the socket kept,
// bound and not listening. It is bound with SO_REUSEADDR, as listen_on binds, so a socket of this program
// can still listen on the port; until one does, a connect to it is refused. An endpoint binds UDP on its port
// too: a port taken there is left.
int free_port()
{
	for (;;) {
		const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
		const int one = 1;
		setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		sockaddr_in a{};
		a.sin_family = AF_INET;
		a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		socklen_t n = sizeof(a);
		if (fd < 0 || bind(fd, (sockaddr *)&a, n) != 0 || getsockname(fd, (sockaddr *)&a, &n) != 0)
			die("no port: %s", strerror(errno));
		const int u = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
		const bool udp_free = u >= 0 && bind(u, (sockaddr *)&a, n) == 0;
		close(u);
		if (udp_free)
			return ntohs(a.sin_port);
	}
}

double since(uint64_t t0) { return (now_ns() - t0) / 1e9; }

// a server holding shard 3, at pace (0: as fast as it goes)
int server(double pace)
{
	const int p = free_port();
	auto *s = new ShardServer(LO, p, pace, [](int q) { return q == 3; });	// lives as long as the test program
	s->start();
	return p;
}

void test_serves_what_it_holds()
{
	const int p = server(0);
	CHECK(fetch_shard(LO, p, 3, 3u << 20, 5, never));
	CHECK(fetch_shard(LO, p, 3, 1, 5, never));	// a shard smaller than a chunk
}

void test_refuses_what_it_does_not_hold()
{
	const int p = server(0);
	const uint64_t t0 = now_ns();
	CHECK(!fetch_shard(LO, p, 4, 1u << 20, 5, never));
	CHECK(since(t0) < 1);
}

void test_paced()
{
	const int p = server(10);	// 10 MB/s: 2 MB in 0.2 s at least
	const uint64_t t0 = now_ns();
	CHECK(fetch_shard(LO, p, 3, 2000000, 5, never));
	CHECK(since(t0) >= 0.19);
	CHECK(since(t0) < 2);
}

void test_paced_together()
{
	const int p = server(10);	// 10 MB/s in all: two fetches of 1 MB at once take 0.2 s at least
	const uint64_t t0 = now_ns();
	bool a = false;
	std::thread t([&] { a = fetch_shard(LO, p, 3, 1000000, 5, never); });
	const bool b = fetch_shard(LO, p, 3, 1000000, 5, never);
	t.join();
	CHECK(a && b);
	CHECK(since(t0) >= 0.19);
	CHECK(since(t0) < 2);
}

// SERVE_MAX fetches served at once; one more is told to wait, waits for its turn longer than it waits for a
// source that sends nothing (stall_s), and is served
void test_served_in_turn()
{
	const int p = server(1);	// 1 MB/s in all: the first SERVE_MAX fetches of 1 MB end after 2 s
	const uint64_t t0 = now_ns();
	std::atomic<int> ok{ 0 };
	std::vector<std::thread> ts;
	for (int k = 0; k <= SERVE_MAX; k++)
		ts.emplace_back([&] { ok += fetch_shard(LO, p, 3, 1000000, 1.5, never); });
	for (std::thread &t : ts)
		t.join();
	CHECK(ok == SERVE_MAX + 1);
	CHECK(since(t0) >= (SERVE_MAX + 1) * 0.99);
}

void test_nobody_there()
{
	const uint64_t t0 = now_ns();
	CHECK(!fetch_shard(LO, free_port(), 3, 1u << 20, 20, never));
	CHECK(since(t0) < 5);		// nobody listens: refused (here at once; the connect's limit is 3 s), not
					// the 20 s stall
}

// a node asked to end while it connects to a source that refuses (the connect is tried again until its 3 s are
// over) or does not answer: the fetch gives up within a fifth of a second of being told to
void test_given_up_connecting()
{
	for (const std::string &to : { LO, std::string("10.255.255.1") }) {	// refused; nothing answers (or no route)
		const uint64_t t0 = now_ns();
		auto told = [&] { return since(t0) > 0.3; };
		CHECK(!fetch_shard(to, free_port(), 3, 1u << 20, 20, told));
		CHECK(since(t0) < 0.6);
	}
}

void test_given_up()
{
	const int p = server(1);	// 1 MB/s: 5 MB would take 5 s
	std::atomic<bool> stop{ false };
	std::thread t([&] {
		usleep(300000);
		stop = true;
	});
	const uint64_t t0 = now_ns();
	const bool ok = fetch_shard(LO, p, 3, 5000000, 20, [&] { return stop.load(); });
	t.join();
	CHECK(!ok);
	CHECK(since(t0) < 1.5);
}

// a source that answers yes and then sends `give` bytes of the `bytes` asked for, and then either
// closes (dies) or holds the connection open without sending (stopped)
int bad_source(uint64_t give, bool hold)
{
	const int p = free_port();
	const int lfd = listen_on(LO, p);
	std::thread([lfd, give, hold] {
		const int fd = accept_one(lfd);
		char ask[16];
		size_t got = 0;
		while (got < sizeof(ask)) {
			const ssize_t r = recv(fd, ask + got, sizeof(ask) - got, 0);
			if (r <= 0)
				break;
			got += (size_t)r;
		}
		const uint32_t yes = 1;
		(void)!send(fd, &yes, 4, MSG_NOSIGNAL);
		std::vector<char> b(give, 0);
		(void)!send(fd, b.data(), b.size(), MSG_NOSIGNAL);
		if (hold)
			sleep(5);
		close(fd);
		close(lfd);
	}).detach();
	return p;
}

// a newer load gives up a fetch whose source took the connection and does not answer (a process
// stopped, a machine about to be gone): at once, not after the 20 s stall
void test_given_up_before_the_answer()
{
	const int p = free_port();
	const int lfd = listen_on(LO, p);	// the kernel takes the connection; nobody answers
	std::atomic<bool> stop{ false };
	std::thread t([&] {
		usleep(300000);
		stop = true;
	});
	const uint64_t t0 = now_ns();
	const bool ok = fetch_shard(LO, p, 3, 1u << 20, 20, [&] { return stop.load(); });
	t.join();
	close(lfd);
	CHECK(!ok);
	CHECK(since(t0) < 1.5);
}

void test_source_dies()
{
	const int p = bad_source(1u << 20, false);
	const uint64_t t0 = now_ns();
	CHECK(!fetch_shard(LO, p, 3, 4u << 20, 20, never));
	CHECK(since(t0) < 2);
}

void test_source_stops()
{
	const int p = bad_source(1u << 20, true);
	const uint64_t t0 = now_ns();
	CHECK(!fetch_shard(LO, p, 3, 4u << 20, 0.5, never));
	CHECK(since(t0) >= 0.45);
	CHECK(since(t0) < 2);
}

// the storage's checkpoints (disk_storage.h): written by a thread of their own, read from memory until then
// a run's directory, gone with the test (declared before the stores in it)
struct RunDir {
	std::string d;
	RunDir()
	{
		char t[] = "/tmp/store-test-XXXXXX";
		d = mkdtemp(t) ? t : "";
	}
	~RunDir()
	{
		if (!d.empty())
			(void)!system(("rm -rf '" + d + "'").c_str());
	}
};

std::vector<char> bytes(size_t n, char c)
{
	std::vector<char> v(n);
	for (size_t i = 0; i < n; i++)
		v[i] = (char)(c + i % 97);
	return v;
}

bool file_is(const std::string &p, const std::vector<char> &want)
{
	std::ifstream f(p, std::ios::binary);
	if (!f)
		return false;
	std::vector<char> got((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
	return got == want;
}

bool gone(const std::string &p)
{
	struct stat sb;
	return stat(p.c_str(), &sb) != 0;
}

// A store's reads (off the caller's thread, but for one not written yet), waited for
struct Reads {
	std::mutex m;
	std::condition_variable cv;
	int n = 0;
	bool ok = false;
	std::vector<char> data;
	explicit Reads(DiskStorage &s)
	{
		s.read_done = [this](uint32_t, int, int32_t, bool k, std::vector<char> &&d) {
			std::lock_guard<std::mutex> g(m);
			ok = k;
			data = std::move(d);
			n++;
			cv.notify_all();
		};
	}
	bool get(DiskStorage &s, uint32_t r, int q, int32_t st, std::vector<char> &got)
	{
		std::unique_lock<std::mutex> l(m);
		const int want = n + 1;
		l.unlock();
		s.checkpoint_read(r, q, st);
		l.lock();
		cv.wait(l, [&] { return n >= want; });
		got = data;
		return ok;
	}
};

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


void test_checkpoint_read_before_written()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStorage s(d, 0, { 1 });
	Reads reads(s);
	s.hold_writer(true);				// nothing is written until it is let go
	const std::vector<char> want = bytes(3u << 20, 'b');
	CHECK(s.checkpoint_put(1, 2, 3, std::vector<char>(want)));
	CHECK(s.waiting() == 1 && gone(d + "/n0/checkpoints/1_2_3"));
	std::vector<char> got;
	CHECK(reads.get(s, 1, 2, 3, got) && got == want);	// from memory
	s.hold_writer(false);
	s.flush();
	CHECK(s.waiting() == 0 && s.written() == 1);
	CHECK(file_is(d + "/n0/checkpoints/1_2_3", want));
	got.clear();
	CHECK(reads.get(s, 1, 2, 3, got) && got == want);	// from the file now
	CHECK(!reads.get(s, 1, 2, 4, got));
	s.hold_writer(true);				// a read does not wait for the writes
	CHECK(s.checkpoint_put(1, 2, 5, bytes(1000, 'x')));
	got.clear();
	CHECK(reads.get(s, 1, 2, 3, got) && got == want && s.waiting() == 1);
	s.hold_writer(false);
	s.flush();
}

// An incarnation learnt is written at once, and the next start goes on from it
void test_incarnation_kept()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	{
		DiskStorage s(d, 0, { 1 });
		CHECK(s.incarnation == 1);
		s.incarnation_kept(7);
		CHECK(s.incarnation == 7);
	}
	DiskStorage s(d, 0, { 1 });
	CHECK(s.incarnation == 8);
}

void test_checkpoint_dropped_or_put_again()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStorage s(d, 0, { 1 });
	Reads reads(s);
	s.hold_writer(true);
	CHECK(s.checkpoint_put(1, 0, 2, bytes(1000, 'c')));
	s.checkpoint_drop(1, 0, 2);
	std::vector<char> got;
	CHECK(!reads.get(s, 1, 0, 2, got));		// dropped before it was written: gone at once
	const std::vector<char> second = bytes(2000, 'd');
	CHECK(s.checkpoint_put(1, 0, 3, bytes(1000, 'c')));
	s.checkpoint_drop(1, 0, 3);
	CHECK(s.checkpoint_put(1, 0, 3, std::vector<char>(second)));
	s.hold_writer(false);
	s.flush();
	CHECK(s.written() == 1);			// neither the dropped one nor the one put again over
	CHECK(gone(d + "/n0/checkpoints/1_0_2"));
	CHECK(file_is(d + "/n0/checkpoints/1_0_3", second));
	CHECK(s.checkpoint_put(1, 0, 1, bytes(1000, 'a')));
	s.flush();
	CHECK(s.written() == 2 && !gone(d + "/n0/checkpoints/1_0_1"));
	s.checkpoint_drop(1, 0, 1);				// dropped once written
	s.flush();
	CHECK(gone(d + "/n0/checkpoints/1_0_1"));
	CHECK(!reads.get(s, 1, 0, 1, got));
}

// What waits to be written is bounded: a checkpoint that would take it past max_unwritten is not taken (a
// copy less), one put again counts once, and one alone is taken whatever its size
void test_checkpoint_bounded()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStorage s(d, 0, { 1 });
	Reads reads(s);
	const size_t most = s.max_unwritten = 3u << 20;	// a node's own (layout/node_budget.h)
	s.hold_writer(true);
	CHECK(s.checkpoint_put(1, 0, 1, bytes(most / 2, 'a')));
	CHECK(!s.checkpoint_put(1, 0, 2, bytes(most / 2 + 1, 'b')));
	std::vector<char> got;
	CHECK(!reads.get(s, 1, 0, 2, got));
	CHECK(s.checkpoint_put(1, 0, 3, bytes(most / 4, 'c')));
	CHECK(s.checkpoint_put(1, 0, 1, bytes(most * 3 / 4, 'd')));	// put again: in place of its own bytes
	CHECK(!s.checkpoint_put(1, 0, 4, bytes(1, 'e')));
	s.checkpoint_drop(1, 0, 3);
	CHECK(s.checkpoint_put(1, 0, 4, bytes(most / 4, 'e')));
	s.hold_writer(false);
	s.flush();
	CHECK(s.written() == 2 && s.waiting() == 0);
	CHECK(s.checkpoint_put(1, 0, 5, bytes(most * 2, 'f')));		// alone: taken
	s.flush();
	CHECK(file_is(d + "/n0/checkpoints/1_0_5", bytes(most * 2, 'f')));
}

void test_checkpoint_written_before_the_end()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const std::vector<char> want = bytes(3u << 20, 'e');
	{
		DiskStorage s(d, 0, { 1 });
		s.max_unwritten = 4u << 20;		// both may wait
		s.hold_writer(true);
		CHECK(s.checkpoint_put(1, 0, 1, bytes(1u << 20, 'a')));
		CHECK(s.checkpoint_put(1, 4, 5, std::vector<char>(want)));
		CHECK(s.written() == 0);
	}						// the store goes: what was put is written first
	CHECK(file_is(d + "/n0/checkpoints/1_4_5", want));
	FILE *f = fopen((d + "/n0/checkpoints/1_4_6.tmp").c_str(), "w");	// a write a kill cut short
	CHECK(f && fputs("half", f) >= 0 && fclose(f) == 0);
	DiskStorage again(d, 0, { 1 });			// the next incarnation finds it, and not the half
	CHECK(again.incarnation == 2);
	bool found = false;
	for (const StoredCheckpoint &h : again.held)
		found = found || (h.req_id == 1 && h.shard == 4 && h.step == 5);
	CHECK(found && again.held.size() == 2);
	CHECK(gone(d + "/n0/checkpoints/1_4_6.tmp"));
}

// With a storage of a rate and a latency a checkpoint takes the latency and its bytes at that rate to write,
// and to read back from the storage; one not written yet is read from memory at once
void test_checkpoint_at_rate()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStorage s(d, 0, { 1 }, StorageSpec{ 10, 100 });	// 10 MB/s and 100 ms: 2 MB in 0.3 s
	Reads reads(s);
	const std::vector<char> want = bytes(2000000, 'r');
	s.hold_writer(true);
	CHECK(s.checkpoint_put(1, 0, 1, std::vector<char>(want)));
	std::vector<char> got;
	uint64_t t = now_ns();
	CHECK(reads.get(s, 1, 0, 1, got) && got == want);
	CHECK(now_ns() - t < 100000000);		// from memory
	t = now_ns();
	s.hold_writer(false);
	s.flush();
	CHECK(now_ns() - t >= 300000000);		// written
	got.clear();
	t = now_ns();
	CHECK(reads.get(s, 1, 0, 1, got) && got == want);
	CHECK(now_ns() - t >= 300000000);		// read back
}

// A store ended while it reads a checkpoint back at the storage's rate (2 MB at 1 MB/s: 2 s) stops the read at
// once: nobody waits for it (its node is ending); the checkpoint stays as it was
void test_checkpoint_read_stops_at_the_end()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const std::vector<char> want = bytes(2000000, 'e');
	{
		DiskStorage s(d, 0, { 1 });
		CHECK(s.checkpoint_put(1, 0, 1, std::vector<char>(want)));
		s.flush();
	}
	auto *s = new DiskStorage(d, 0, { 1 }, StorageSpec{ 1, 0 });
	CHECK(s->held.size() == 1);
	std::atomic<int> told{ 0 };
	s->read_done = [&](uint32_t, int, int32_t, bool, std::vector<char> &&) { told++; };
	s->checkpoint_read(1, 0, 1);
	usleep(200000);					// reading
	const uint64_t t0 = now_ns();
	delete s;
	// what the end cuts short is the wait for the rate, 1.8 s more; the file's read itself is not, and takes what the
	// host's disk takes (its cache dropped when it was written: 130 ms for 2 MB on a shared host, more at times)
	CHECK(since(t0) < 1.0);
	CHECK(told == 0);
	CHECK(file_is(d + "/n0/checkpoints/1_0_1", want));
}

// ---- the weights (model/weights.h), from a GGUF made here: a load stops where it is when told to

// a GGUF of n f32 tensors t<i>, each 8 MiB (two of the load's 4 MiB windows): its path
std::string weights_file(int n)
{
	const std::string path = "/tmp/runtime-tests-weights-" + std::to_string(getpid()) + ".gguf";
	ggml_init_params ip = { (size_t)n * (8u << 20) + (size_t)n * ggml_tensor_overhead() + 4096, nullptr, false };
	ggml_context *ctx = ggml_init(ip);
	gguf_context *g = gguf_init_empty();
	gguf_set_val_str(g, "general.architecture", "test");
	for (int i = 0; i < n; i++) {
		ggml_tensor *t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1024);
		ggml_set_name(t, ("t" + std::to_string(i)).c_str());
		for (int64_t j = 0; j < ggml_nelements(t); j++)
			((float *)t->data)[j] = (float)(i * 7 + j % 13);
		gguf_add_tensor(g, t);
	}
	if (!gguf_write_to_file(g, path.c_str(), false))
		die("cannot write %s", path.c_str());
	gguf_free(g);
	ggml_free(ctx);
	return path;
}

void test_load_stops()
{
	const int n = 6;
	const std::string path = weights_file(n);
	GgufModel m;
	m.open(path);
	WeightSpec spec;
	spec.want = [](const std::string &) { return true; };
	spec.repackable = [](const std::string &) { return false; };
	spec.is_id = [](const std::string &) { return false; };
	spec.private_mem = true;	// a node's: read into its own memory, a window at a time
	int asked = 0;
	spec.stop = [&] {
		asked++;
		return false;
	};
	{
		Weights w;
		CHECK(w.load(m, spec) && w.priv == (size_t)n * (8u << 20));
		CHECK(asked == 2 * n);		// before each tensor and each window after its first
		float v = 0;
		ggml_backend_tensor_get(w.get("t5"), &v, 4 * 14, sizeof(v));
		CHECK(v == 5 * 7 + 1);
	}
	for (int at : { 1, 2, 5 }) {		// told before the first tensor, mid-tensor, mid-load
		asked = 0;
		spec.stop = [&] { return ++asked >= at; };
		Weights w;
		CHECK(!w.load(m, spec));
		CHECK(asked == at && w.priv == (size_t)((at - 1) / 2) * (8u << 20));	// the tensors read whole
	}
	unlink(path.c_str());
}

// A cut that is not one range of the file (a range of every row's inputs) is gathered through the same buffer
// whether its bytes are read or taken from the file's mapping (mmap mode, the file mapped for a tensor placed
// there): the load counts that buffer either way, and sets the same values
void test_load_gathers_mapped()
{
	const std::string path = weights_file(2);
	GgufModel m;
	m.open(path);
	for (int priv = 0; priv < 2; priv++) {
		WeightSpec spec;
		spec.want = [](const std::string &) { return true; };
		spec.repackable = [](const std::string &) { return false; };
		spec.is_id = [](const std::string &) { return false; };
		spec.ranges = [](const std::string &name) {
			return name == "t1" ? TensorRanges{ 0, { { 512, 1024 } } } : TensorRanges{};	// t0 whole: in mmap mode, mapped
		};
		spec.private_mem = priv;
		fflush(stdout);
		const pid_t pid = fork();
		if (pid == 0) {
			if (!freopen("/dev/null", "w", stderr))
				_exit(2);
			Weights w;
			if (!w.load(m, spec))
				_exit(3);
			// 1024 rows of 2048 inputs (8 KiB): the window gathers 512 rows' 512 inputs at a time
			if (w.buffers.gather != 512 * 512 * sizeof(float) || (w.buffers.read == 0) != !priv ||
			    w.mapped != (priv ? 0 : 8u << 20) || w.priv != (priv ? 8u << 20 : 0) + (2u << 20))
				_exit(4);
			for (int64_t r : { 0, 511, 512, 1023 })
				for (int64_t c : { 0, 511 }) {
					float v = 0;
					ggml_backend_tensor_get(w.get("t1"), &v, (size_t)(r * 512 + c) * sizeof(v), sizeof(v));
					if (v != (float)(7 + (r * 2048 + 512 + c) % 13))
						_exit(5);
				}
			_exit(0);
		}
		int st = 0;
		waitpid(pid, &st, 0);
		CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
	}
	unlink(path.c_str());
}

// a plan of one node with these lines after the layout
std::string plan_with(const std::string &lines)
{
	static int k = 0;
	const std::string path = "/tmp/runtime-tests-plan-" + std::to_string(getpid()) + "-" + std::to_string(k++);
	std::ofstream(path) << "model m.gguf\ndir /tmp\nlayout 1 1 1\nnode 0 127.0.0.1 9000\n" << lines;
	return path;
}

// read_plan(path) ends the program (die) or not, in a child
bool plan_refused(const std::string &path)
{
	fflush(stdout);		// the child's exit would write what is buffered again
	const pid_t pid = fork();
	if (pid == 0) {
		if (!freopen("/dev/null", "w", stderr))
			_exit(2);
		read_plan(path);
		_exit(0);
	}
	int st = 0;
	waitpid(pid, &st, 0);
	unlink(path.c_str());
	return !(WIFEXITED(st) && WEXITSTATUS(st) == 0);
}

// the device's lines: the padding's numbers, its cache (needed with a pad line), its storage
void test_plan_pad()
{
	const std::string dev = "cache_kib 512\n";
	const std::string pa = plan_with("pad 21.4 21.4 0.4\n" + dev),
			  pb = plan_with("pad 21.4 22.4 0.4\n" + dev + "storage_mbs 20\nstorage_ms 0.5\n");
	const RunPlan a = read_plan(pa), b = read_plan(pb);
	unlink(pa.c_str());
	unlink(pb.c_str());
	CHECK(a.dev.ops == 21.4 && a.dev.sw == 21.4 && a.dev.gbs == 0.4 && a.dev.cache == 512 * 1024 &&
	      !a.dev.storage.on());
	CHECK(b.dev.ops == 21.4 && b.dev.sw == 22.4 && b.dev.gbs == 0.4 && b.dev.storage.mbs == 20 &&
	      b.dev.storage.ms == 0.5);
	const uint64_t rows = b.dev.storage.ns(17, 3328);	// a decode step's rows on shard 0 of 14 x 16
	CHECK(rows + 1 >= 8500000 + 166400 && rows <= 8500000 + 166400);
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4 sleep\n" + dev)));	// the padding's mode, retired
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4 spun\n" + dev)));
	CHECK(plan_refused(plan_with("pad 21.4 21.4\n" + dev)));
	CHECK(plan_refused(plan_with("threads 2\npad 21.4 21.4 0.4\n" + dev)));
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4\n")));		// no cache
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0\n" + dev)));		// no bandwidth
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4\n" + dev + "host_gbs 40\n")));	// not a line
	CHECK(plan_refused(plan_with("storage_ms -1\n")));
	CHECK(!plan_refused(plan_with("threads 2\n")));
	CHECK(!plan_refused(plan_with("storage_mbs 20\nstorage_ms 0.5\n")));		// storage without padding
	// the device's core, wall ns: with a pad line only
	const std::string pc = plan_with("pad 21.4 21.4 0.4\n" + dev + "core 60256 26432 6720000\n");
	const RunPlan k = read_plan(pc);
	unlink(pc.c_str());
	CHECK(k.dev.core.in == 60256 && k.dev.core.out == 26432 && k.dev.core.per_s == 6720000 && k.dev.core.on() && !a.dev.core.on());
	CHECK(plan_refused(plan_with("core 60256 26432 6720000\n")));
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4\n" + dev + "core 60256 26432\n")));
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4\n" + dev + "core 60256 26432 6720000 1\n")));
	// the device's socket limits, bytes: both, above 0
	const std::string ps = plan_with("socket_max 4194304 212992\n");
	const RunPlan c = read_plan(ps);
	unlink(ps.c_str());
	CHECK(c.sock.rmem == 4194304 && c.sock.wmem == 212992 && c.sock.said() && !a.sock.said());
	CHECK(plan_refused(plan_with("socket_max 4194304\n")));
	CHECK(plan_refused(plan_with("socket_max 4194304 0\n")));
	CHECK(plan_refused(plan_with("socket_max 4194304 4194304 4194304\n")));
}

// the network's facts: a node's link and the most a datagram carries, the plan's lines (absent: 100 Mbit/s,
// 1200 bytes), not settings
// a counts line (log.h): "counts", the kind, then each count of a struct as name=value, named as the struct names
// it, in its order, a prefix before each; what experiments.run reads
void test_counts_line()
{
	Endpoint::EndpointCounts c;
	c.in_tcp = 1;
	c.lost = 9;
	c.lost_at_cap = 2;
	CountsLine l("net");
	l.add(c, "x_");
	l.put("y", 3);
	CHECK(l.s == "counts net x_in_tcp=1 x_in_udp=0 x_in_mc=0 x_in_bytes=0 x_out_tcp=0 x_out_udp=0 x_out_mc=0 "
		     "x_out_bytes=0 x_lost=9 x_lost_at_cap=2 x_lost_at_buffer=0 x_link_held=0 x_link_wait_most_ns=0 y=3");
}

void test_plan_network()
{
	const std::string pa = plan_with("link_mbit 2.5\ndatagram_max 1400\npace_link 1\n"), pb = plan_with("");
	const RunPlan a = read_plan(pa), b = read_plan(pb);
	unlink(pa.c_str());
	unlink(pb.c_str());
	CHECK(a.link.mbit == 2.5 && a.link.datagram_max == 1400 && b.link.mbit == 100 && b.link.datagram_max == 1200);
	CHECK(a.pace_link && !b.pace_link);
	CHECK(plan_refused(plan_with("link_mbit 0\n")));
	CHECK(plan_refused(plan_with("datagram_max 0\n")));
	CHECK(plan_refused(plan_with("datagram_max 70000\n")));
	CHECK(plan_refused(plan_with("set link_mbit 10\n")));
	CHECK(plan_refused(plan_with("set datagram_max 2100\n")));
}

std::vector<char> floats(std::initializer_list<float> v)
{
	std::vector<char> b(v.size() * sizeof(float));
	memcpy(b.data(), v.begin(), b.size());
	return b;
}

float word(const std::vector<char> &b, size_t i)
{
	float f;
	memcpy(&f, b.data() + i * sizeof(float), sizeof(f));
	return f;
}

// an all-reduce's arithmetic (protocol/reduce.h)
void test_reduce()
{
	std::string why;
	// in rank order, each added to the sum so far: 1 + 1e8 rounds to 1e8, so the first word is 0; the
	// other way round, 1
	const std::vector<std::vector<char>> p = { floats({ 1, 2 }), floats({ 1e8f, 3 }), floats({ -1e8f, 4 }) };
	std::vector<char> s = reduce_floats(p, 8, why);
	CHECK(why.empty() && s.size() == 8 && word(s, 0) == 0 && word(s, 1) == 9);
	s = reduce_floats({ p[2], p[1], p[0] }, 8, why);
	CHECK(word(s, 0) == 1 && word(s, 1) == 9);
	// each node's own first, as it is, in rank order, then the rest added: a share and a logit each; shares alone
	s = reduce_floats({ floats({ 5, 1 }), floats({ 6, 2 }), floats({ 7, 3 }) }, 4, why);
	CHECK(s == floats({ 5, 6, 7, 6 }));
	CHECK(reduce_floats({ floats({ 5, 1 }), floats({ 6, 2 }) }, 0, why) == floats({ 5, 1, 6, 2 }));
	// a slice: its own rank's with that node's own before it
	CHECK(reduce_floats({ floats({ 1 }), floats({ 9, 2 }), floats({ 3 }) }, 4, why) == floats({ 9, 6 }));
	CHECK(why.empty());
	// in slices: slice s of what is added (whole words, as even as they go), and the P slices of the sum, each its own
	// rank's own bytes and then that slice of the partial sums added, joined, are the sum
	CHECK(slice_of(40, 0, 3).at == 0 && slice_of(40, 0, 3).size == 12 && slice_of(40, 1, 3).at == 12 && slice_of(40, 2, 3).at == 24 &&
	      slice_of(40, 2, 3).size == 16 && slice_of(6, 0, 2).size == 0 && slice_of(6, 1, 2).at == 0 && slice_of(6, 1, 2).size == 4);
	{
		std::vector<std::vector<char>> parts;
		for (int k = 0; k < 3; k++) {
			std::vector<float> f = { 100.0f + (float)k };	// its own
			for (int i = 0; i < 10; i++)
				f.push_back(i * 0.37f + k * 1e7f - (k == 2 ? 2e7f : 0));
			parts.emplace_back((const char *)f.data(), (const char *)(f.data() + f.size()));
		}
		const std::vector<char> whole = reduce_floats(parts, 40, why);
		std::vector<std::vector<char>> sums;
		for (int sl = 0; sl < 3; sl++) {
			const ByteRange r = slice_of(40, sl, 3);
			std::vector<std::vector<char>> slices;
			for (int k = 0; k < 3; k++) {
				std::vector<char> d;
				if (k == sl)
					d.assign(parts[k].begin(), parts[k].begin() + 4);
				d.insert(d.end(), parts[k].begin() + 4 + (long)r.at, parts[k].begin() + 4 + (long)(r.at + r.size));
				slices.push_back(std::move(d));
			}
			sums.push_back(reduce_floats(slices, r.size, why));
		}
		CHECK(whole.size() == 3 * 4 + 40 && join_slices({ &sums[0], &sums[1], &sums[2] }, 4) == whole && why.empty());
	}
	// the head's: the highest logit, the lowest token of equals, whatever their order; a partner's partial sum is its
	// rows' best and then its stages' shards', one after another
	auto best = [](int32_t token, float logit) { return best_bytes(BestToken{ token, logit }); };
	s = best_of({ best(7, 1), best(8, 3), best(9, 3) }, why);
	CHECK(s == best(8, 3));
	CHECK(best_of({ best(9, 3), best(8, 3), best(7, 1) }, why) == best(8, 3));
	auto cat = [](std::vector<std::vector<char>> bs) {
		std::vector<char> o;
		for (const auto &b : bs)
			o.insert(o.end(), b.begin(), b.end());
		return o;
	};
	const std::vector<char> partner = cat({ best(50, 2), best(3, 4), best(9, 4) });
	CHECK(best_of({ partner, best(60, 1) }, why) == best(3, 4));
	CHECK(best_of({ best(60, 1), partner, best(2, 4) }, why) == best(2, 4) && why.empty());
	// fewer bytes than are added, what is added not of floats, the head's not of bests of 8 bytes: none, and why
	CHECK(reduce_floats({ floats({ 1 }), floats({ 1, 2 }) }, 8, why).empty() && !why.empty());
	why.clear();
	CHECK(reduce_floats({ floats({ 1, 2 }), floats({ 1, 2 }) }, 6, why).empty() && !why.empty());
	why.clear();
	CHECK(best_of({ floats({ 1, 2, 3 }), floats({ 1, 2, 3 }) }, why).empty() && !why.empty());
	why.clear();
	CHECK(reduce_floats({}, 0, why).empty() && best_of({}, why).empty() && why.empty());
}

// the CPU's turns: by claim (fewer tokens, then the lower request), equal claims in the order they were
// asked for; the holder is outranked by a claim before its own waiting, and yields to it
void test_turns()
{
	auto order_of = [](const std::vector<uint64_t> &claims) {
		CpuTurns cpu;
		std::vector<int> order;
		cpu.lock(CpuTurns::claim(1, 0));
		std::vector<std::thread> th;
		for (int k = 0; k < (int)claims.size(); k++) {
			th.emplace_back([&, k] {
				cpu.lock(claims[k]);
				order.push_back(k);
				cpu.unlock();
			});
			sleep_ns(20000000);	// each asks before the next
		}
		cpu.unlock();
		for (auto &t : th)
			t.join();
		return order;
	};
	const uint64_t a = CpuTurns::claim(1, 7);
	CHECK((order_of({ a, a, a, a }) == std::vector<int>{ 0, 1, 2, 3 }));
	CHECK((order_of({ CpuTurns::claim(8, 1), CpuTurns::claim(1, 9), CpuTurns::claim(8, 0), CpuTurns::claim(1, 9), CpuTurns::claim(4, 5) }) ==
	       std::vector<int>{ 1, 3, 4, 2, 0 }));
	CHECK(CpuTurns::claim(1, 0xffffffffu) < CpuTurns::claim(2, 0) && CpuTurns::claim(0, 0) < CpuTurns::claim(1, 0));

	CpuTurns cpu;
	std::vector<int> order;
	cpu.lock(CpuTurns::claim(8, 3));
	const bool alone = !cpu.outranked();
	std::thread later([&] {			// after the holder: no matter
		cpu.lock(CpuTurns::claim(8, 4));
		order.push_back(2);
		cpu.unlock();
	});
	sleep_ns(20000000);
	const bool behind = !cpu.outranked();
	std::thread first([&] {			// before it
		cpu.lock(CpuTurns::claim(1, 9));
		order.push_back(1);
		cpu.unlock();
	});
	for (int i = 0; i < 1000 && !cpu.outranked(); i++)
		sleep_ns(1000000);
	const bool outranked = cpu.outranked();
	order.push_back(0);
	cpu.yield();				// to the one before it, then back before the one after it
	order.push_back(3);
	const bool again = !cpu.outranked();
	cpu.unlock();
	later.join();
	first.join();
	CHECK(alone);
	CHECK(behind);
	CHECK(outranked);
	CHECK(again);
	CHECK((order == std::vector<int>{ 0, 1, 3, 2 }));
}

// a shard server destroyed while it serves a fetch: its threads end at once, the fetch fails
void test_shard_server_ends()
{
	const int p = free_port();
	auto *srv = new ShardServer(LO, p, 1, [](int q) { return q == 3; });	// 1 MB/s: 5 MB take 5 s
	srv->start();
	std::atomic<bool> ok{ true };
	std::thread t([&] { ok = fetch_shard(LO, p, 3, 5000000, 20, never); });
	usleep(300000);
	const uint64_t t0 = now_ns();
	delete srv;
	CHECK(since(t0) < 1);
	t.join();
	CHECK(!ok);
}

// ---- the protocol's network (endpoint.h), endpoints on one loop, on the loopback

// a plan of a node at each port, in order (a layout of as many: endpoint k at ports[k])
RunPlan plan_of(const std::vector<int> &ports)
{
	RunPlan p;
	p.lay.N = (int)ports.size();
	for (int pt : ports)
		p.addr.push_back({ LO, pt });
	return p;
}

// the loop run until done() or s seconds: whether done
bool run_until(Loop &loop, double s, const std::function<bool()> &done)
{
	const uint64_t end = now_ns() + (uint64_t)(s * 1e9);
	bool ok = false;
	loop.run(1000000, [&] {
		if (done()) {
			ok = true;
			loop.stop();
		} else if (now_ns() > end)
			loop.stop();
	});
	return ok;
}

Msg numbered(int k, size_t bytes)
{
	Msg m = make_msg(1, (uint32_t)k, 0, 0, 0);
	m.data.resize(bytes);
	for (size_t i = 0; i < bytes; i++)
		m.data[i] = (char)(k * 31 + i * 7);
	return m;
}

bool intact(const Msg &m, int k, size_t bytes)
{
	if (m.h.req_id != (uint32_t)k || m.data.size() != bytes || m.h.bytes != bytes)
		return false;
	for (size_t i = 0; i < bytes; i++)
		if (m.data[i] != (char)(k * 31 + i * 7))
			return false;
	return true;
}

// the device's core's time (device/core.h): high work first come, first served, touching spans one; low work only where
// none runs; what low work would have had of a time; the spans that ended before the low work's start, or before the
// time charged when none runs, forgotten
void test_core_timeline()
{
	CoreTimeline c;
	c.low_from(0);
	CHECK(c.high(100, 10) == 110 && c.high(105, 10) == 120 && c.spans() == 1);	// behind the first; touching it
	CHECK(c.high(200, 5) == 205 && c.spans() == 2 && c.free_at() == 205);
	CHECK(c.high(150, 0) == 205 && c.spans() == 2 && c.free_at() == 205);		// nothing charged
	CHECK(c.low_end(90, 50) == 160 && c.low_end(90, 100) == 215 && c.low_end(130, 10) == 140 && c.low_end(110, 5) == 125);
	CHECK(c.idle(90, 210) == 95 && c.idle(110, 115) == 0 && c.idle(120, 200) == 80);
	c.low_from(150);
	CHECK(c.high(300, 1) == 301 && c.spans() == 2);			// [100, 120) forgotten
	c.low_none();
	CHECK(c.high(400, 1) == 401 && c.spans() == 1);
}

// The device's core (node_core.h) on a node's endpoint: a datagram is read only once the core has done what the one
// before it charged (in), and an event of the protocol that came meanwhile waits for it too, before the next datagram;
// what a node sends leaves once its core has sent it (out), held until RELEASE_EARLY before then, in order
void test_core_gate()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	std::vector<uint64_t> at;
	std::vector<int> order;
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	Endpoint b(plan, 1, LO, pb, loop, [&](Msg &&m) {
		at.push_back(now_ns());
		order.push_back((int)m.h.req_id);
	});
	NodeCore ca(loop, CoreCosts{ 0, 2000000, 0 }), cb(loop, CoreCosts{ 3000000, 0, 0 });
	a.core = &ca;
	b.core = &cb;
	a.start();
	b.start();
	const uint64_t t0 = now_ns();
	for (int k = 0; k < 4; k++)
		a.datagram(1, numbered(k, 10));
	CHECK(ca.counts.core_out == 4 && ca.counts.core_held == 4 && ca.free_at() >= t0 + 8000000);
	uint64_t ran = 0;
	bool asked = false;
	CHECK(run_until(loop, 2, [&] {
		if (at.size() == 1 && !asked) {
			asked = true;
			cb.run([&] { ran = now_ns(); });
		}
		return at.size() == 4 && ran;
	}));
	CHECK(order == std::vector<int>({ 0, 1, 2, 3 }) && cb.counts.core_in == 4);
	CHECK(at[0] >= t0 + 1500000);			// its first datagram's out, less RELEASE_EARLY
	for (size_t k = 1; k < at.size(); k++)
		CHECK(at[k] - at[k - 1] >= 2900000);	// in, less the time from its charge to the protocol
	CHECK(ran >= at[0] + 2900000 && ran <= at[1]);	// the event before the next datagram
}

// The core's own time (node_core.h): datagrams that wait for it are each at the time the one before freed it, to the
// ns, however late the loop gets to them; what an event sends is charged from the event's time on; the first at its
// stamp, when it came, not when the loop read it
void test_core_time()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	NodeCore cb(loop, CoreCosts{ 1000000, 500000, 0 });
	std::vector<uint64_t> t, read;
	uint64_t free_after_send = 0;
	Endpoint *bp = nullptr;
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	Endpoint b(plan, 1, LO, pb, loop, [&](Msg &&) {
		t.push_back(cb.time());
		read.push_back(now_ns());
		if (t.size() == 3) {
			bp->datagram(0, numbered(9, 10));
			free_after_send = cb.free_at();
		}
	});
	bp = &b;
	b.core = &cb;
	a.start();
	b.start();
	const uint64_t t0 = now_ns();
	for (int k = 0; k < 6; k++)	// a charges nothing: all six come at once
		a.datagram(1, numbered(k, 10));
	CHECK(run_until(loop, 2, [&] { return t.size() == 6; }));
	CHECK(t[0] >= t0 && t[0] <= read[0]);
	for (size_t k = 1; k < t.size(); k++)
		CHECK(t[k] - t[k - 1] == (k == 3 ? 1500000u : 1000000u));	// in; after the third, its datagram's out too
	CHECK(free_after_send == t[2] + 1500000);
	CHECK(cb.counts.core_in == 6 && cb.counts.core_out == 1);
}

// The loop behind the core (NodeCore::left_late): each datagram late by its own span, the time behind their union. A
// burst that left late together counts its span once; a span apart from the one before counts whole; one that
// begins inside the counted time counts only what is past it
void test_core_behind()
{
	Loop loop;
	NodeCore c(loop, CoreCosts{ 1000, 1000, 0 });
	for (int k = 0; k < 5; k++)		// sent at 100..104, all left at 200
		c.left_late(100 + k, 200);
	CHECK(c.counts.core_late == 5 && c.counts.core_late_ns == 100 + 99 + 98 + 97 + 96);
	CHECK(c.counts.core_behind_ns == 100);
	c.left_late(300, 310);			// apart: whole
	CHECK(c.counts.core_behind_ns == 110);
	c.left_late(305, 330);			// from inside what is counted: only 310..330
	CHECK(c.counts.core_behind_ns == 130);
	c.left_late(320, 330);			// within it: nothing more
	CHECK(c.counts.core_behind_ns == 130 && c.counts.core_late == 8);
}

// A run with no emulated links (pace_link: endpoint.h): what an endpoint sends goes on its link up one message after
// another at the link's rate, given the kernel as it goes on (RELEASE_EARLY early at most), a message over a
// connection behind the datagrams before it; the datagrams waiting for the link or on it at most the send buffer's
// room (DATAGRAM_CHARGE each), one more lost there; room again once the link has taken them
void test_link_paced()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	RunPlan plan = plan_of({ pa, pb });
	plan.pace_link = true;
	plan.link.mbit = 8;	// 1200 bytes and the header: about 1.26 ms
	const uint64_t each = plan.link.ns(1200);
	std::vector<uint64_t> at;
	std::vector<int> order;
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	Endpoint b(plan, 1, LO, pb, loop, [&](Msg &&m) {
		at.push_back(now_ns());
		order.push_back((int)m.h.req_id);
	});
	a.bufs.out = 4 * DATAGRAM_CHARGE;
	a.start();
	b.start();
	const uint64_t t0 = now_ns();
	for (int k = 0; k < 6; k++)	// the first four fit in the send buffer, the last two are lost
		a.datagram(1, numbered(k, 1200));
	a.send(1, numbered(9, 1200));	// behind the four
	CHECK(a.counts.lost == 2 && a.counts.lost_at_buffer == 2 && a.counts.link_held == 4);
	CHECK(a.counts.link_wait_most_ns > 3 * each && a.counts.link_wait_most_ns <= 4 * each);
	CHECK(run_until(loop, 2, [&] { return at.size() == 5; }));
	CHECK(order == std::vector<int>({ 0, 1, 2, 3, 9 }));
	for (size_t k = 0; k < at.size(); k++)
		CHECK(at[k] + Endpoint::RELEASE_EARLY >= t0 + k * each);
	a.datagram(1, numbered(10, 1200));	// the link has taken them: room again
	CHECK(run_until(loop, 2, [&] { return at.size() == 6; }));
	CHECK(order.back() == 10 && a.counts.lost == 2);
}

// messages of every size, some written in many pieces (3 MiB, the socket's buffer 32 KiB) and read across
// turns: all come, whole and in order (sent so that what waits keeps within OUT_BUDGET: test_budget)
void test_messages_in_order()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	std::vector<Msg> got;
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	Endpoint b(plan, 1, LO, pb, loop, [&](Msg &&m) { got.push_back(std::move(m)); });
	a.start();
	b.start();
	auto size = [](int k) { return k % 50 == 7 ? (size_t)(3u << 20) + k : (size_t)(k * 997) % 5000; };
	for (int k = 0; k < 200; k++) {
		if (a.queued_bytes() + sizeof(MsgHeader) + size(k) > Endpoint::OUT_BUDGET)
			CHECK(run_until(loop, 5, [&] { return a.queued_bytes() == 0; }));
		a.send(1, numbered(k, size(k)));
	}
	CHECK(run_until(loop, 10, [&] { return got.size() == 200; }));
	for (int k = 0; k < 200; k++)
		CHECK(intact(got[k], k, size(k)));
	CHECK(a.counts.lost == 0 && a.queued_bytes() == 0 && a.connections_out() == 1 && b.connections_in() == 1);
}

// a message to itself comes in the loop's next pass, not inside the call that sends it
void test_to_itself()
{
	Loop loop;
	const int pa = free_port();
	const RunPlan plan = plan_of({ pa });
	std::vector<Msg> got;
	Endpoint a(plan, 0, LO, pa, loop, [&](Msg &&m) { got.push_back(std::move(m)); });
	a.start();
	a.send(0, numbered(5, 10));
	CHECK(got.empty());
	CHECK(run_until(loop, 1, [&] { return got.size() == 1; }));
	CHECK(intact(got[0], 5, 10) && a.connections_out() == 0);
}

// a node's datagrams that wait for its link up (NodeNetwork::wake_at): the call comes at the time asked or a little after,
// in a pass of the loop, which wakes for it between its ticks; each time asked, a call
void test_wake_at()
{
	Loop loop;
	const int pa = free_port();
	const RunPlan plan = plan_of({ pa });
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	a.start();
	std::vector<uint64_t> woken;
	a.on_wake = [&] {
		woken.push_back(now_ns());
		if (woken.size() == 2)
			loop.stop();
	};
	const uint64_t t0 = now_ns();
	a.wake_at(t0 + 60000000);
	a.wake_at(t0 + 20000000);
	loop.run(10000000000ULL, [] {});	// a tick each 10 s: not what wakes it
	CHECK(woken.size() == 2 && woken[0] >= t0 + 20000000 && woken[1] >= t0 + 60000000 && since(t0) < 2);
}

// A dilated run's clock (base/clock.h, RunClock), d = 2: the device's runs half as fast as the host's from the run's
// origin; a wait of the device's time takes twice as long on the host, a sleep and the loop's alike; the plan's
// dilation line needs log_t0
void test_dilated_clock()
{
	struct Undilate {
		~Undilate() { dilate(0, 1); }
	} undo;
	const uint64_t h0 = host_ns();
	dilate(h0, 2);
	CHECK(device_at(h0) == h0 && host_at(h0 + 1000000) == h0 + 2000000 && device_at(h0 + 2000000) == h0 + 1000000);
	CHECK(host_span(10000000) == 20000000 && device_span(20000000) == 10000000);
	CHECK(host_ms(200) == 400 && host_ms(-1) == -1 && host_ms(0) == 0);
	uint64_t s0 = host_ns(), d0 = now_ns();
	sleep_ns(20000000);	// the device's 20 ms: the host's 40
	CHECK(host_ns() - s0 >= 40000000 && now_ns() - d0 >= 20000000 && host_ns() - s0 < 1000000000);
	Loop loop;
	const int pa = free_port();
	const RunPlan plan = plan_of({ pa });
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	a.start();
	uint64_t woke = 0;
	a.on_wake = [&] {
		woke = host_ns();
		loop.stop();
	};
	s0 = host_ns();
	d0 = now_ns();
	a.wake_at(d0 + 20000000);
	loop.run(10000000000ULL, [] {});
	CHECK(woke >= s0 + 40000000 && woke < s0 + 1000000000);
	dilate(0, 1);
	const std::string p = plan_with("log_t0 5\ndilation 2\n");
	const RunPlan r = read_plan(p);
	unlink(p.c_str());
	CHECK(r.dilation == 2 && r.log_t0 == 5);
	CHECK(plan_refused(plan_with("dilation 2\n")));		// no origin
	CHECK(plan_refused(plan_with("log_t0 5\ndilation 0.5\n")));
	CHECK(!plan_refused(plan_with("dilation 1\n")));
}

// nobody listens: the connect given up after CONNECT_S, the message lost; for CONNECT_S after, the messages to
// that peer lost at once; the one after that makes a new connection
void test_port_closed()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	a.start();
	const uint64_t t0 = now_ns();
	a.send(1, numbered(0, 10));
	CHECK(a.connections_out() == 1);
	CHECK(run_until(loop, 3, [&] { return a.counts.lost == 1; }));
	CHECK(since(t0) >= CONNECT_S * 0.95 && since(t0) < CONNECT_S + 0.5);
	CHECK(a.connections_out() == 0);
	a.send(1, numbered(1, 10));
	CHECK(a.counts.lost == 2 && a.connections_out() == 0);
	run_until(loop, CONNECT_S + 0.1, never);
	a.send(1, numbered(2, 10));
	CHECK(a.counts.lost == 2 && a.connections_out() == 1);
}

// a peer that starts listening after the first message to it (within CONNECT_S): the connect tried again,
// the message not lost
void test_peer_starts_late()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	std::vector<Msg> got;
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	std::unique_ptr<Endpoint> b;
	a.start();
	const uint64_t t0 = now_ns();
	a.send(1, numbered(0, 10));
	CHECK(run_until(loop, 3, [&] {
		if (!b && since(t0) > 0.3) {
			b = std::make_unique<Endpoint>(plan, 1, LO, pb, loop, [&](Msg &&m) { got.push_back(std::move(m)); });
			b->start();
		}
		return got.size() == 1;
	}));
	CHECK(intact(got[0], 0, 10) && a.counts.lost == 0);
}

// the peer's process gone (its sockets closed): the connection reset, what it held lost, the next message lost,
// and the messages for CONNECT_S after; then a new connection to the peer started again
void test_reset()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	std::vector<Msg> got;
	auto deliver = [&](Msg &&m) { got.push_back(std::move(m)); };
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	a.start();
	auto b = std::make_unique<Endpoint>(plan, 1, LO, pb, loop, deliver);
	b->start();
	a.send(1, numbered(0, 10));
	CHECK(run_until(loop, 3, [&] { return got.size() == 1; }));
	b.reset();
	CHECK(run_until(loop, 1, [&] { return a.connections_out() == 0; }));	// its end seen
	a.send(1, numbered(1, 10));
	CHECK(a.counts.lost == 1);
	a.send(1, numbered(2, 10));
	CHECK(a.counts.lost == 2);
	b = std::make_unique<Endpoint>(plan, 1, LO, pb, loop, deliver);
	b->start();
	run_until(loop, 0.5, never);
	a.send(1, numbered(3, 10));		// less than CONNECT_S after the failure
	CHECK(a.counts.lost == 3 && a.connections_out() == 0);
	run_until(loop, CONNECT_S - 0.4, never);
	a.send(1, numbered(4, 10));
	CHECK(run_until(loop, 3, [&] { return got.size() == 2; }));
	CHECK(intact(got[1], 4, 10) && a.counts.lost == 3);
}

// a peer that takes the connection and reads nothing: what waits for it is at most OUT_BUDGET beyond its first
// message, the rest lost; the loop goes on
void test_budget()
{
	Loop loop;
	const int pa = free_port(), pb = free_port();
	const RunPlan plan = plan_of({ pa, pb });
	const int lfd = listen_on(LO, pb);	// the kernel takes the connection; nobody reads
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	a.start();
	const size_t mib = 1u << 20, whole = mib + sizeof(MsgHeader);
	for (int k = 0; k < 40; k++)
		a.send(1, numbered(k, mib));
	CHECK(a.counts.lost == 40 - Endpoint::OUT_BUDGET / whole);
	CHECK(a.queued_bytes() == Endpoint::OUT_BUDGET / whole * whole);
	std::atomic<bool> posted{ false };
	std::thread t([&] {
		usleep(200000);
		loop.post([&] { posted = true; });
	});
	const bool came = run_until(loop, 2, [&] { return posted.load(); });
	t.join();
	CHECK(came);
	CHECK(a.queued_bytes() < Endpoint::OUT_BUDGET && a.connections_out() == 1);	// some written
	const uint64_t lost = a.counts.lost;
	for (int k = 0; k < 40; k++)
		a.send(1, numbered(k, mib));
	CHECK(a.queued_bytes() <= Endpoint::OUT_BUDGET && a.counts.lost > lost);
	close(lfd);
}

// Beyond OUT_BUDGET, a message of at most OUT_SMALL still goes to a peer with nothing waiting (a question or an
// answer, when values fill the budget); a larger one, or one more to that peer, is lost
void test_out_small()
{
	Loop loop;
	const int pa = free_port(), pb = free_port(), pc = free_port();
	const RunPlan plan = plan_of({ pa, pb, pc });
	const int lb = listen_on(LO, pb), lc = listen_on(LO, pc);	// the kernel takes the connections; nobody reads
	Endpoint a(plan, 0, LO, pa, loop, [](Msg &&) {});
	a.start();
	const size_t hdr = sizeof(MsgHeader);
	a.send(1, numbered(0, Endpoint::OUT_BUDGET - hdr - 100));	// alone: it goes
	CHECK(a.counts.lost == 0);
	a.send(2, numbered(1, Endpoint::OUT_SMALL - hdr + 1));
	CHECK(a.counts.lost == 1);
	a.send(2, numbered(2, Endpoint::OUT_SMALL - hdr));
	CHECK(a.counts.lost == 1 && a.queued_bytes() == Endpoint::OUT_BUDGET - 100 + Endpoint::OUT_SMALL);
	a.send(2, numbered(3, 10));
	a.send(1, numbered(4, 10));
	CHECK(a.counts.lost == 3);
	close(lb);
	close(lc);
}

// n endpoints on loop, the plan's nodes, each counting the messages it gets (got[k]); the tests of CONN_MAX are of
// endpoint 0's (each other makes one connection at most)
struct Many {
	std::vector<int> ports;
	RunPlan plan;
	std::vector<int> got;
	std::vector<std::unique_ptr<Endpoint>> e;
	Many(Loop &loop, int n) : got(n, 0)
	{
		for (int k = 0; k < n; k++)
			ports.push_back(free_port());
		plan = plan_of(ports);
		for (int k = 0; k < n; k++) {
			e.push_back(std::make_unique<Endpoint>(plan, k, LO, ports[k], loop, [this, k](Msg &&) { got[k]++; }));
			e.back()->start();
		}
	}
};

// A node's connections out are at most CONN_MAX: one more ends the one idle longest, and nothing is lost (the
// next message to its peer makes a new one)
void test_conns_out_capped()
{
	Loop loop;
	const size_t most = Endpoint::CONN_MAX;
	Many m(loop, (int)most + 2);
	Endpoint &a = *m.e[0];
	for (int k = 1; k <= (int)most + 1; k++) {
		a.send(k, numbered(k, 10));
		CHECK(run_until(loop, 2, [&] { return m.got[k] == 1; }));
		CHECK(a.connections_out() <= most);
	}
	CHECK(a.connections_out() == most && a.counts.lost == 0 && a.counts.lost_at_cap == 0);
	a.send(1, numbered(1, 10));	// its connection was the one ended
	CHECK(run_until(loop, 2, [&] { return m.got[1] == 2; }));
	CHECK(a.connections_out() == most && a.counts.lost == 0);
}

// A node's connections in are at most CONN_MAX: one more waits while the one in idle longest is asked to end. Its
// peer ends it, nothing lost, and takes it as a sign of nothing: its next message goes at once, on a new
// connection (a connection its peer ended without asking would lose it, as a peer's process gone)
void test_conns_in_capped()
{
	Loop loop;
	const size_t most = Endpoint::CONN_MAX;
	Many m(loop, (int)most + 2);
	Endpoint &a = *m.e[0];
	for (int k = 1; k <= (int)most + 1; k++) {
		m.e[k]->send(0, numbered(k, 10));
		CHECK(run_until(loop, 2, [&] { return m.got[0] == k; }));
		CHECK(a.connections_in() <= most);
	}
	CHECK(a.connections_in() == most);
	CHECK(run_until(loop, 1, [&] { return m.e[1]->connections_out() == 0; }));	// asked, it ended it
	CHECK(m.e[2]->connections_out() == 1);
	m.e[1]->send(0, numbered(1, 10));
	CHECK(run_until(loop, 2, [&] { return m.got[0] == (int)most + 2; }));
	CHECK(a.connections_in() <= most);
	for (int k = 1; k <= (int)most + 1; k++)
		CHECK(m.e[k]->counts.lost == 0);
}

// A UDP socket's buffers as the budget counts them (net.h, udp_bufs): a chunk's values in pieces of a datagram
// and the small datagrams, each charged DATAGRAM_CHARGE; the kernel's count of a buffer is no more (twice what it
// is asked: the same, when the size may be forced), and a socket bound with them keeps that many pieces
void test_udp_bufs()
{
	const Layout lay = ring_layout(14, 16, 224, 3, 0);	// a node a shard
	const Link link;
	const Settings set;
	// a partial sum a token, what a stage hands on, the head's input
	const UdpBuffers b = udp_bufs(lay, link, set, 8192, 32768, 8192);
	// a chunk's input: 8 x 32 KiB, pieces of 1200; on a partner of the head, the 16 shards' of stage 0 its best
	CHECK(b.in == (219 + 16 + SMALL_DATAGRAMS) * DATAGRAM_CHARGE);
	CHECK(b.out == (219 + 55 + SMALL_DATAGRAMS) * DATAGRAM_CHARGE);	// that to the next stage, a partial sum
	// the stage's 15 others' sums, and the head's: the other 15 partners' on the last stage, a datagram each (17
	// bests, 136 bytes), more than the head's input elsewhere, 7 pieces
	CHECK(b.multicast == (15 * 55 + 15 + SMALL_DATAGRAMS) * DATAGRAM_CHARGE);
	// one shard a stage: the last stage the partner of the 13 others, no other partner; the head's input elsewhere
	const UdpBuffers one = udp_bufs(ring_layout(14, 1, 14, 3, 0), link, set, 8192, 32768, 8192);
	CHECK(one.in == (219 + 13 + SMALL_DATAGRAMS) * DATAGRAM_CHARGE);
	CHECK(one.multicast == (7 + SMALL_DATAGRAMS) * DATAGRAM_CHARGE);
	// two stages of 70 shards: a partner gives the best of 70, 568 bytes, a datagram
	CHECK(udp_bufs(ring_layout(2, 70, 140, 1, 0), link, set, 8192, 32768, 8192).multicast ==
	      (69 * 55 + 69 + SMALL_DATAGRAMS) * DATAGRAM_CHARGE);
	CHECK(udp_bufs(ring_layout(1, 1, 1, 1, 0), link, set, 8192, 32768, 8192).multicast == 0);
	const int fd = udp_bind(LO, free_port(), b);
	int in = 0, out = 0;
	socklen_t n = sizeof(int);
	CHECK(getsockopt(fd, SOL_SOCKET, SO_RCVBUF, &in, &n) == 0 && getsockopt(fd, SOL_SOCKET, SO_SNDBUF, &out, &n) == 0);
	CHECK(in <= b.in && out <= b.out);
	if (geteuid() == 0)
		CHECK(in == b.in && out == b.out);
	// the buffer keeps the datagrams it is counted for: that many pieces sent to it, none read, all come
	sockaddr_in to{};
	socklen_t tl = sizeof(to);
	CHECK(getsockname(fd, (sockaddr *)&to, &tl) == 0);
	const int tx = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	const std::vector<char> piece(sizeof(MsgHeader) + link.datagram_max, 'p');
	const int want = 219 + SMALL_DATAGRAMS;
	for (int k = 0; k < want; k++)
		CHECK(sendto(tx, piece.data(), piece.size(), 0, (sockaddr *)&to, sizeof(to)) == (ssize_t)piece.size());
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	std::vector<char> got(piece.size() + 1);
	int kept = 0;
	while (recv(fd, got.data(), got.size(), MSG_DONTWAIT) == (ssize_t)piece.size())
		kept++;
	CHECK(kept == want);
	close(tx);
	close(fd);
	// a size the kernel does not give (over the host's limit, unless it may be forced) is named, never taken short:
	// the node does not start (udp_bufs_short)
	CHECK(udp_bufs_short(b).empty());
	auto limit = [](const char *name) {
		std::ifstream f(std::string("/proc/sys/net/core/") + name);
		int64_t v = 0;
		f >> v;
		return v;
	};
	const int64_t rmem = limit("rmem_max"), wmem = limit("wmem_max");
	CHECK(rmem > 0 && wmem > 0);
	const int probe = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
	const int half = (int)std::min<int64_t>(2 * rmem, INT32_MAX);
	const bool forced = setsockopt(probe, SOL_SOCKET, SO_RCVBUFFORCE, &half, sizeof(half)) == 0;
	close(probe);
	for (int k = 0; k < 3; k++) {
		UdpBuffers big = b;
		(k == 0 ? big.in : k == 1 ? big.out : big.multicast) = 4 * (k == 1 ? wmem : rmem);
		const std::string why = udp_bufs_short(big);
		CHECK(forced ? why.empty() : why.find(k == 1 ? "net.core.wmem_max" : "net.core.rmem_max") != std::string::npos);
		// never beyond the device's limit (the plan's socket_max), even where it may be forced: named, not asked
		big.max = { 2 * rmem - 1, 2 * wmem - 1 };
		CHECK(udp_bufs_short(big).find(k == 1 ? "the device's net.core.wmem_max" : "the device's net.core.rmem_max") !=
		      std::string::npos);
		CHECK(bufs_over(big) == udp_bufs_short(big));
	}
	// the budget's check of the device's limits (bufs_over): the largest receive buffer, in or multicast, and the
	// send buffer against them, and the TCP and fetch buffers; at the limits they fit
	UdpBuffers dev = b;
	dev.max = { b.multicast / 2, b.out / 2 };
	CHECK(bufs_over(dev).empty() && udp_bufs_short(dev).empty());
	dev.max.rmem = b.multicast / 2 - 1;
	CHECK(bufs_over(dev).find("receive buffer asks 1115136 bytes, more than the device's net.core.rmem_max, 1115135") !=
	      std::string::npos);
	dev.max = { b.multicast / 2, b.out / 2 - 1 };
	CHECK(bufs_over(dev).find("send buffer") != std::string::npos);
	dev.max = { 1 << 30, TCP_BUF - 1 };
	dev.out = 0;
	CHECK(bufs_over(dev).find("a TCP connection's send buffer") != std::string::npos);
	dev.max = { FETCH_BUF - 1, 1 << 30 };
	dev.in = dev.multicast = 0;
	CHECK(bufs_over(dev).find("a fetch's receive buffer") != std::string::npos);
}

// Messages larger than IN_BUDGET from several peers at once: read one at a time (the other readers wait for
// room, TCP holding their senders back), each whole
void test_in_budget()
{
	Loop loop;
	Many m(loop, 4);
	std::vector<Msg> got;
	m.e[0].reset();		// a in its place, keeping what comes
	Endpoint a(m.plan, 0, LO, m.ports[0], loop, [&](Msg &&x) { got.push_back(std::move(x)); });
	a.start();
	const size_t big = Endpoint::IN_BUDGET + 12345;
	for (int k = 1; k <= 3; k++)
		m.e[k]->send(0, numbered(k, big));
	CHECK(run_until(loop, 10, [&] { return got.size() == 3; }));
	for (const Msg &x : got)
		CHECK(intact(x, (int)x.h.req_id, big));
}

// A requester's address, learnt from its datagrams and carried by what a node passes on from it (K_RELAY): a node the
// requester never reached can then send it datagrams (the answers to its pulls); a node that passes on what it did not
// have from the requester directly carries nothing
void test_requester_address_carried()
{
	Loop loop;
	const int p0 = free_port(), p1 = free_port(), pc = free_port(), pd = free_port();
	const RunPlan plan = plan_of({ p0, p1 });		// nodes 0 and 1; client endpoints 2 and 3; requesters 4, 5 and 6
	std::vector<Msg> at0, at1, at4, at5;
	auto into = [](std::vector<Msg> &v) { return [&v](Msg &&m) { v.push_back(std::move(m)); }; };
	Endpoint n0(plan, 0, LO, p0, loop, into(at0)), n1(plan, 1, LO, p1, loop, into(at1));
	Endpoint r4(plan, 4, LO, pc, loop, into(at4)), r5(plan, 5, LO, pd, loop, into(at5));
	for (Endpoint *e : { &n0, &n1, &r4, &r5 })
		e->start();
	auto from = [](int src, Msg m) {
		m.h.src = src;
		return m;
	};
	auto passed = [&](int src, int to, const Msg &inner) {	// a K_RELAY of src's to node `to`
		Msg w = from(src, make_msg(K_RELAY, 0, 0, to, 0));
		w.data = pack_inner(inner);
		return w;
	};
	n1.datagram(4, from(1, numbered(0, 10)));		// node 1 never heard requester 4: lost
	CHECK(n1.counts.lost == 1);
	// requester 4's question to node 1 through node 0, which it reaches: node 0 learns where requester 4 is from its
	// datagram, and passes it on (as its own, as the protocol does) with that address
	r4.datagram(0, passed(4, 1, from(4, numbered(1, 10))));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 1; }));
	CHECK(at0[0].h.aux == 0 && relayed_from(at0[0]) == 4);
	n0.datagram(1, from(0, std::move(at0[0])));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 1; }));
	CHECK(relayed_from(at1[0]) == 4 && at1[0].h.aux == pc && at1[0].h.aux2 == ipv4_bits(LO));
	n1.datagram(4, from(1, numbered(2, 10)));
	CHECK(run_until(loop, 2, [&] { return at4.size() == 1; }));
	CHECK(intact(at4[0], 2, 10) && n1.counts.lost == 1);
	// the same over a connection, for requester 5
	r5.datagram(0, from(5, numbered(3, 10)));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 2; }));
	n0.send(1, from(0, passed(5, 1, from(5, numbered(4, 10)))));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 2; }));
	CHECK(at1[1].h.aux == pd);
	n1.datagram(5, from(1, numbered(5, 10)));
	CHECK(run_until(loop, 2, [&] { return at5.size() == 1; }));
	CHECK(intact(at5[0], 5, 10) && n1.counts.lost == 1);
	// requester 6's message, which node 0 never had from it: passed on without an address, node 1 cannot reach it
	n0.datagram(1, from(0, passed(6, 1, from(6, numbered(6, 10)))));
	CHECK(run_until(loop, 2, [&] { return at1.size() == 3; }));
	CHECK(relayed_from(at1[2]) == 6 && at1[2].h.aux == 0);
	n1.datagram(6, from(1, numbered(7, 10)));
	CHECK(n1.counts.lost == 2);
}

// A client endpoint is at its device's node's address, its port + CLIENT_PORT_OFFSET; a requester is not in the plan.
// A node's process has both of its device's endpoints: what one sends the other (its sibling) is handed over in the
// process, by datagram or connection alike, nothing sent on the network
void test_device_endpoints()
{
	Loop loop;
	const int p0 = free_port(), p1 = free_port();
	const RunPlan plan = plan_of({ p0, p1 });		// nodes 0 and 1; client endpoints 2 and 3; requesters from 4
	std::string ip;
	int port = 0;
	CHECK(plan_address(plan, 3, ip, port) && ip == LO && port == p1 + CLIENT_PORT_OFFSET);
	CHECK(plan_address(plan, 1, ip, port) && port == p1 && !plan_address(plan, 4, ip, port) && !plan_address(plan, -1, ip, port));
	std::vector<Msg> at0, at2;
	Endpoint n0(plan, 0, LO, p0, loop, [&](Msg &&m) { at0.push_back(std::move(m)); });
	Endpoint c2(plan, 2, LO, p0 + CLIENT_PORT_OFFSET, loop, [&](Msg &&m) { at2.push_back(std::move(m)); });
	n0.sibling = &c2;
	c2.sibling = &n0;
	c2.link_free = n0.link_free;
	Msg a = numbered(1, 10), b = numbered(2, 10);
	a.h.src = 0;
	b.h.src = 2;
	n0.datagram(2, std::move(a));
	c2.send(0, std::move(b));
	CHECK(run_until(loop, 2, [&] { return at0.size() == 1 && at2.size() == 1; }));
	CHECK(intact(at2[0], 1, 10) && intact(at0[0], 2, 10));
	CHECK(n0.counts.out_udp == 0 && c2.counts.out_tcp == 0 && n0.counts.lost == 0 && c2.counts.lost == 0);
}

struct Test {
	const char *name;
	void (*f)();
};

} // namespace

int main()
{
	const Test tests[] = {
		{ "serves_what_it_holds", test_serves_what_it_holds },
		{ "refuses_what_it_does_not_hold", test_refuses_what_it_does_not_hold },
		{ "paced", test_paced },
		{ "paced_together", test_paced_together },
		{ "served_in_turn", test_served_in_turn },
		{ "nobody_there", test_nobody_there },
		{ "given_up_connecting", test_given_up_connecting },
		{ "given_up", test_given_up },
		{ "given_up_before_the_answer", test_given_up_before_the_answer },
		{ "source_dies", test_source_dies },
		{ "source_stops", test_source_stops },
		{ "rows_served", test_rows_served },
		{ "rows_next", test_rows_next },
		{ "rows_silent", test_rows_silent },
		{ "rows_storage", test_rows_storage },
		{ "checkpoint_read_before_written", test_checkpoint_read_before_written },
		{ "checkpoint_dropped_or_put_again", test_checkpoint_dropped_or_put_again },
		{ "incarnation_kept", test_incarnation_kept },
		{ "checkpoint_bounded", test_checkpoint_bounded },
		{ "checkpoint_written_before_the_end", test_checkpoint_written_before_the_end },
		{ "checkpoint_at_rate", test_checkpoint_at_rate },
		{ "checkpoint_read_stops_at_the_end", test_checkpoint_read_stops_at_the_end },
		{ "load_stops", test_load_stops },
		{ "load_gathers_mapped", test_load_gathers_mapped },
		{ "plan_pad", test_plan_pad },
		{ "plan_network", test_plan_network },
		{ "counts_line", test_counts_line },
		{ "reduce", test_reduce },
		{ "turns", test_turns },
		{ "shard_server_ends", test_shard_server_ends },
		{ "messages_in_order", test_messages_in_order },
		{ "to_itself", test_to_itself },
		{ "core_timeline", test_core_timeline },
		{ "core_gate", test_core_gate },
		{ "core_time", test_core_time },
		{ "core_behind", test_core_behind },
		{ "link_paced", test_link_paced },
		{ "wake_at", test_wake_at },
		{ "dilated_clock", test_dilated_clock },
		{ "port_closed", test_port_closed },
		{ "peer_starts_late", test_peer_starts_late },
		{ "reset", test_reset },
		{ "budget", test_budget },
		{ "out_small", test_out_small },
		{ "conns_out_capped", test_conns_out_capped },
		{ "conns_in_capped", test_conns_in_capped },
		{ "udp_bufs", test_udp_bufs },
		{ "in_budget", test_in_budget },
		{ "requester_address_carried", test_requester_address_carried },
		{ "device_endpoints", test_device_endpoints },
	};
	for (const Test &t : tests) {
		const int before = failed;
		t.f();
		printf("%s %s\n", failed == before ? "ok    " : "FAILED", t.name);
	}
	printf("%d failed\n", failed);
	return failed ? 1 : 0;
}
