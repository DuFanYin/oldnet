// Unit tests of the runtime's parts that need no model: copying a share between two share servers
// (copy.h), on this host's loopback.
//
//   runtime-tests        every test; a line per test, and "N failed" at the end (exit 1 if any)
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "swarm/net/net.h"
#include "swarm/runtime/copy.h"
#include "swarm/runtime/store.h"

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

// a server holding seat 3, at pace (0: as fast as it goes)
int server(double pace)
{
	const int p = port_next++;
	auto *s = new ShareServer(LO, p, pace, [](int q) { return q == 3; });	// lives as long as the test program
	s->start();
	return p;
}

void test_copies_what_it_holds()
{
	const int p = server(0);
	CHECK(copy_share(LO, p, 3, 3u << 20, 5, never));
	CHECK(copy_share(LO, p, 3, 1, 5, never));	// a share smaller than a chunk
}

void test_refuses_what_it_does_not_hold()
{
	const int p = server(0);
	const uint64_t t0 = now_ns();
	CHECK(!copy_share(LO, p, 4, 1u << 20, 5, never));
	CHECK(since(t0) < 1);
}

void test_paced()
{
	const int p = server(10);	// 10 MB/s: 2 MB in 0.2 s at least
	const uint64_t t0 = now_ns();
	CHECK(copy_share(LO, p, 3, 2000000, 5, never));
	CHECK(since(t0) >= 0.19);
	CHECK(since(t0) < 2);
}

void test_nobody_there()
{
	const uint64_t t0 = now_ns();
	CHECK(!copy_share(LO, port_next++, 3, 1u << 20, 20, never));
	CHECK(since(t0) < 5);		// refused: given up after the connect's 3 s, not the 20 s stall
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
	const bool ok = copy_share(LO, p, 3, 5000000, 20, [&] { return stop.load(); });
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

void test_source_dies()
{
	const int p = bad_source(1u << 20, false);
	const uint64_t t0 = now_ns();
	CHECK(!copy_share(LO, p, 3, 4u << 20, 20, never));
	CHECK(since(t0) < 2);
}

void test_source_stops()
{
	const int p = bad_source(1u << 20, true);
	const uint64_t t0 = now_ns();
	CHECK(!copy_share(LO, p, 3, 4u << 20, 0.5, never));
	CHECK(since(t0) >= 0.45);
	CHECK(since(t0) < 2);
}

// the storage's saves (store.h): written by a thread of their own, read from memory until then
// a run's directory, gone with the test (declared before the stores in it)
struct RunDir {
	std::string d;
	RunDir()
	{
		char t[] = "/tmp/swarm-store-XXXXXX";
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

void test_save_read_before_written()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStore s(d, 0, { 1 });
	CHECK(s.save_put(1, 0, 1, bytes(64u << 20, 'a')));	// the writer is busy with it a while
	const std::vector<char> want = bytes(3u << 20, 'b');
	CHECK(s.save_put(1, 2, 3, std::vector<char>(want)));
	std::vector<char> got;
	CHECK(s.save_get(1, 2, 3, got) && got == want);
	s.flush();
	CHECK(s.waiting() == 0);
	CHECK(file_is(d + "/n0/saves/1_2_3", want));
	got.clear();
	CHECK(s.save_get(1, 2, 3, got) && got == want);	// from the file now
	CHECK(!s.save_get(1, 2, 4, got));
}

void test_save_dropped_or_put_again()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	DiskStore s(d, 0, { 1 });
	CHECK(s.save_put(1, 0, 1, bytes(64u << 20, 'a')));
	CHECK(s.save_put(1, 0, 2, bytes(1000, 'c')));
	s.save_drop(1, 0, 2);
	std::vector<char> got;
	CHECK(!s.save_get(1, 0, 2, got));		// dropped before it was written: gone at once
	const std::vector<char> second = bytes(2000, 'd');
	CHECK(s.save_put(1, 0, 3, bytes(1000, 'c')));
	s.save_drop(1, 0, 3);
	CHECK(s.save_put(1, 0, 3, std::vector<char>(second)));
	s.flush();
	CHECK(gone(d + "/n0/saves/1_0_2"));
	CHECK(file_is(d + "/n0/saves/1_0_3", second));
	s.save_drop(1, 0, 1);				// dropped once written
	s.flush();
	CHECK(gone(d + "/n0/saves/1_0_1"));
	CHECK(!s.save_get(1, 0, 1, got));
}

void test_save_written_before_the_end()
{
	const RunDir rd;
	const std::string &d = rd.d;
	CHECK(!d.empty());
	const std::vector<char> want = bytes(3u << 20, 'e');
	{
		DiskStore s(d, 0, { 1 });
		CHECK(s.save_put(1, 0, 1, bytes(64u << 20, 'a')));
		CHECK(s.save_put(1, 4, 5, std::vector<char>(want)));
	}						// the store goes: what was put is written first
	CHECK(file_is(d + "/n0/saves/1_4_5", want));
	DiskStore again(d, 0, { 1 });			// the next incarnation finds it
	CHECK(again.inc == 2);
	bool found = false;
	for (const SaveHeld &h : again.held)
		found = found || (h.conv == 1 && h.seat == 4 && h.step == 5);
	CHECK(found && again.held.size() == 2);
}

struct Test {
	const char *name;
	void (*f)();
};

} // namespace

int main()
{
	const Test tests[] = {
		{ "copies_what_it_holds", test_copies_what_it_holds },
		{ "refuses_what_it_does_not_hold", test_refuses_what_it_does_not_hold },
		{ "paced", test_paced },
		{ "nobody_there", test_nobody_there },
		{ "given_up", test_given_up },
		{ "source_dies", test_source_dies },
		{ "source_stops", test_source_stops },
		{ "save_read_before_written", test_save_read_before_written },
		{ "save_dropped_or_put_again", test_save_dropped_or_put_again },
		{ "save_written_before_the_end", test_save_written_before_the_end },
	};
	for (const Test &t : tests) {
		const int before = failed;
		t.f();
		printf("%s %s\n", failed == before ? "ok    " : "FAILED", t.name);
	}
	printf("%d failed\n", failed);
	return failed ? 1 : 0;
}
