// Unit tests of the runtime's parts that need no model: fetching a shard from a shard server
// (fetch.h), on this host's loopback, a node's storage of checkpoints (store.h), the plan file
// (plan.h), an all-reduce's sum and the CPU's turns (compute.h, shard.h).
//
//   runtime-tests        every test; a line per test, and "N failed" at the end (exit 1 if any)
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "model/util.h"
#include "runtime/compute.h"
#include "runtime/net.h"
#include "runtime/fetch.h"
#include "runtime/plan.h"
#include "runtime/store.h"

namespace {

int failed = 0, port_next = 18100;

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

double since(uint64_t t0) { return (now_ns() - t0) / 1e9; }

// a server holding shard 3, at pace (0: as fast as it goes)
int server(double pace)
{
	const int p = port_next++;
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

void test_nobody_there()
{
	const uint64_t t0 = now_ns();
	CHECK(!fetch_shard(LO, port_next++, 3, 1u << 20, 20, never));
	CHECK(since(t0) < 5);		// nobody listens: refused (here at once; the connect's limit is 3 s), not
					// the 20 s stall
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
	const int p = port_next++;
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
	const int p = port_next++;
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

// the storage's checkpoints (store.h): written by a thread of their own, read from memory until then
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

void test_checkpoint_read_before_written()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStore s(d, 0, { 1 });
	s.hold_writer(true);				// nothing is written until it is let go
	const std::vector<char> want = bytes(3u << 20, 'b');
	CHECK(s.checkpoint_put(1, 2, 3, std::vector<char>(want)));
	CHECK(s.waiting() == 1 && gone(d + "/n0/checkpoints/1_2_3"));
	std::vector<char> got;
	CHECK(s.checkpoint_get(1, 2, 3, got) && got == want);	// from memory
	s.hold_writer(false);
	s.flush();
	CHECK(s.waiting() == 0 && s.written() == 1);
	CHECK(file_is(d + "/n0/checkpoints/1_2_3", want));
	got.clear();
	CHECK(s.checkpoint_get(1, 2, 3, got) && got == want);	// from the file now
	CHECK(!s.checkpoint_get(1, 2, 4, got));
}

void test_checkpoint_dropped_or_put_again()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStore s(d, 0, { 1 });
	s.hold_writer(true);
	CHECK(s.checkpoint_put(1, 0, 2, bytes(1000, 'c')));
	s.checkpoint_drop(1, 0, 2);
	std::vector<char> got;
	CHECK(!s.checkpoint_get(1, 0, 2, got));		// dropped before it was written: gone at once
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
	CHECK(!s.checkpoint_get(1, 0, 1, got));
}

// What waits to be written is bounded: a checkpoint that would take it past MAX_UNWRITTEN is not taken (a
// copy less), one put again counts once, and one alone is taken whatever its size
void test_checkpoint_bounded()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStore s(d, 0, { 1 });
	const size_t most = DiskStore::MAX_UNWRITTEN;
	s.hold_writer(true);
	CHECK(s.checkpoint_put(1, 0, 1, bytes(most / 2, 'a')));
	CHECK(!s.checkpoint_put(1, 0, 2, bytes(most / 2 + 1, 'b')));
	std::vector<char> got;
	CHECK(!s.checkpoint_get(1, 0, 2, got));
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
		DiskStore s(d, 0, { 1 });
		s.hold_writer(true);
		CHECK(s.checkpoint_put(1, 0, 1, bytes(1u << 20, 'a')));
		CHECK(s.checkpoint_put(1, 4, 5, std::vector<char>(want)));
		CHECK(s.written() == 0);
	}						// the store goes: what was put is written first
	CHECK(file_is(d + "/n0/checkpoints/1_4_5", want));
	FILE *f = fopen((d + "/n0/checkpoints/1_4_6.tmp").c_str(), "w");	// a write a kill cut short
	CHECK(f && fputs("half", f) >= 0 && fclose(f) == 0);
	DiskStore again(d, 0, { 1 });			// the next incarnation finds it, and not the half
	CHECK(again.incarnation == 2);
	bool found = false;
	for (const CheckpointHeld &h : again.held)
		found = found || (h.req_id == 1 && h.shard == 4 && h.step == 5);
	CHECK(found && again.held.size() == 2);
	CHECK(gone(d + "/n0/checkpoints/1_4_6.tmp"));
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

void test_plan_pad()
{
	const std::string spun = plan_with("pad 21.4 21.4 0.4\n"), slept = plan_with("pad 21.4 21.4 0.4 sleep\n");
	const Plan a = read_plan(spun), b = read_plan(slept);
	unlink(spun.c_str());
	unlink(slept.c_str());
	CHECK(a.pad_ops == 21.4 && a.pad_sw == 21.4 && a.pad_bw == 0.4 && !a.pad_sleep);
	CHECK(b.pad_ops == 21.4 && b.pad_bw == 0.4 && b.pad_sleep);
	CHECK(plan_refused(plan_with("pad 21.4 21.4 0.4 spun\n")));
	CHECK(plan_refused(plan_with("pad 21.4 21.4\n")));
	CHECK(plan_refused(plan_with("threads 2\npad 21.4 21.4 0.4\n")));
	CHECK(!plan_refused(plan_with("threads 2\n")));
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

void test_reduce_partials()
{
	std::string why;
	// in rank order, each added to the sum so far: 1 + 1e8 rounds to 1e8, so the first word is 0; the
	// other way round, 1
	const std::vector<std::vector<char>> p = { floats({ 1, 2 }), floats({ 1e8f, 3 }), floats({ -1e8f, 4 }) };
	std::vector<char> s = reduce_partials(p, false, 0, why);
	CHECK(why.empty() && s.size() == 8 && word(s, 0) == 0 && word(s, 1) == 9);
	s = reduce_partials(p, false, 1, why);
	CHECK(word(s, 0) == 1 && word(s, 1) == 9);
	s = reduce_partials(p, false, 2, why);
	CHECK(word(s, 0) > 0 && word(s, 0) < 1e-40f && word(s, 1) == nextafterf(9, INFINITY));
	// the head's: the highest logit, the lower rank of equals
	auto best = [](int32_t token, float logit) {
		std::vector<char> b(8);
		memcpy(b.data(), &token, 4);
		memcpy(b.data() + 4, &logit, 4);
		return b;
	};
	s = reduce_partials({ best(7, 1), best(8, 3), best(9, 3) }, true, 0, why);
	CHECK(s == best(8, 3));
	// sizes that do not match: none, and why
	CHECK(reduce_partials({ floats({ 1 }), floats({ 1, 2 }) }, false, 0, why).empty() && !why.empty());
	why.clear();
	CHECK(reduce_partials({ floats({ 1, 2, 3 }), floats({ 1, 2, 3 }) }, true, 0, why).empty() && !why.empty());
	why.clear();
	CHECK(reduce_partials({}, false, 0, why).empty() && why.empty());
}

// the CPU's turns go in the order they were asked for
void test_turns()
{
	Turns cpu;
	std::vector<int> order;
	cpu.lock();
	std::vector<std::thread> th;
	for (int k = 0; k < 4; k++) {
		th.emplace_back([&, k] {
			cpu.lock();
			order.push_back(k);
			cpu.unlock();
		});
		sleep_ns(20000000);	// each asks before the next
	}
	cpu.unlock();
	for (auto &t : th)
		t.join();
	CHECK((order == std::vector<int>{ 0, 1, 2, 3 }));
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
		{ "nobody_there", test_nobody_there },
		{ "given_up", test_given_up },
		{ "given_up_before_the_answer", test_given_up_before_the_answer },
		{ "source_dies", test_source_dies },
		{ "source_stops", test_source_stops },
		{ "checkpoint_read_before_written", test_checkpoint_read_before_written },
		{ "checkpoint_dropped_or_put_again", test_checkpoint_dropped_or_put_again },
		{ "checkpoint_bounded", test_checkpoint_bounded },
		{ "checkpoint_written_before_the_end", test_checkpoint_written_before_the_end },
		{ "plan_pad", test_plan_pad },
		{ "reduce_partials", test_reduce_partials },
		{ "turns", test_turns },
	};
	for (const Test &t : tests) {
		const int before = failed;
		t.f();
		printf("%s %s\n", failed == before ? "ok    " : "FAILED", t.name);
	}
	printf("%d failed\n", failed);
	return failed ? 1 : 0;
}
