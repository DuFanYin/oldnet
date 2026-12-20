// Tests of fetching a shard from a shard server (runtime/node/fetch.h), and a load that stops when asked.
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "tests/runtime/harness.h"
#include "device/clock.h"
#include "gguf.h"
#include "runtime/node/budget.h"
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

using namespace device;
using namespace model;
using namespace protocol;
using namespace runtime;

namespace {

SharedDevice none(CoreCosts{}, StorageSpec{});	// a device whose storage is not emulated: as fast as it goes
const int buf = (int)fetch_chunk;	// a fetch's socket buffers on one host, with no round trip (fetch_buf)

// a server holding shard 3, its device's storage at pace MB/s (0: as fast as it goes)
int server(double pace)
{
	const int p = free_port();
	auto *dev = new SharedDevice(CoreCosts{}, StorageSpec{ pace, 0 });	// both live as long as the test program
	auto *s = new ShardServer(lo, p, buf, *dev, 0, [](int q) { return q == 3; });
	s->start();
	return p;
}

// a source that answers yes and then sends `give` bytes of the `bytes` asked for, and then either
// closes (dies) or holds the connection open without sending (stopped)
int bad_source(uint64_t give, bool hold)
{
	const int p = free_port();
	const int lfd = listen_on(lo, p);
	std::thread([lfd, give, hold] {
		pollfd w = { lfd, POLLIN, 0 };		// the one connection that comes (the listening socket does not block)
		const int fd = poll(&w, 1, -1) == 1 ? accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC) : -1;
		if (fd >= 0)
			tune(fd);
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
		throw std::runtime_error(std::format("cannot write {}", path));
	gguf_free(g);
	ggml_free(ctx);
	return path;
}

}	// namespace

// A fetch's socket buffers (fetch_buf): its source's link up for a round trip at the latest (twice trip_ms), at least
// what a fetch sends at once
TEST(fetch_buffers)
{
	Link link;	// the specification's: 20 Mbit up, 20 ms one way, a jitter of 2 ms on average
	Settings set;
	derive_times(set, link, 16);	// trip_ms: 24
	CHECK(fetch_buf(link, set) == 120000);
	link.delay_ms = link.jitter_ms = 0;	// on one host: no round trip
	derive_times(set, link, 16);
	CHECK(fetch_buf(link, set) == (int)fetch_chunk);
}

TEST(serves_what_it_holds)
{
	const int p = server(0);
	CHECK(fetch_shard(lo, p, buf, 3, 3u << 20, 5, none, never));
	CHECK(fetch_shard(lo, p, buf, 3, 1, 5, none, never));	// a shard smaller than a chunk
}

TEST(refuses_what_it_does_not_hold)
{
	const int p = server(0);
	const uint64_t t0 = device_ns();
	CHECK(!fetch_shard(lo, p, buf, 4, 1u << 20, 5, none, never));
	CHECK(since(t0) < 1);
}

TEST(paced)
{
	const int p = server(10);	// 10 MB/s: 2 MB in 0.2 s at least
	const uint64_t t0 = device_ns();
	CHECK(fetch_shard(lo, p, buf, 3, 2000000, 5, none, never));
	CHECK(since(t0) >= 0.19);
	CHECK(since(t0) < 2);
}

TEST(paced_together)
{
	const int p = server(10);	// 10 MB/s in all: two fetches of 1 MB at once take 0.2 s at least
	const uint64_t t0 = device_ns();
	bool a = false;
	std::thread t([&] { a = fetch_shard(lo, p, buf, 3, 1000000, 5, none, never); });
	const bool b = fetch_shard(lo, p, buf, 3, 1000000, 5, none, never);
	t.join();
	CHECK(a && b);
	CHECK(since(t0) >= 0.19);
	CHECK(since(t0) < 2);
}

// serve_max fetches served at once; one more is told to wait, waits for its turn longer than it waits for a
// source that sends nothing (stall_s), and is served
TEST(served_in_turn)
{
	const int p = server(1);	// 1 MB/s in all: the first serve_max fetches of 1 MB end after 2 s
	const uint64_t t0 = device_ns();
	std::atomic<int> ok{ 0 };
	std::vector<std::thread> ts;
	for (int k = 0; k <= serve_max; k++)
		ts.emplace_back([&] { ok += fetch_shard(lo, p, buf, 3, 1000000, 1.5, none, never); });
	for (std::thread &t : ts)
		t.join();
	CHECK(ok == serve_max + 1);
	CHECK(since(t0) >= (serve_max + 1) * 0.99);
}

TEST(nobody_alive)
{
	const uint64_t t0 = device_ns();
	CHECK(!fetch_shard(lo, free_port(), buf, 3, 1u << 20, 20, none, never));
	CHECK(since(t0) < 5);		// nobody listens: refused (here at once; the connect's limit is 3 s), not
					// the 20 s stall
}

// a node asked to end while it connects to a source that refuses (the connect is tried again until its 3 s are
// over) or does not answer: the fetch gives up within a fifth of a second of being told to
TEST(given_up_connecting)
{
	for (const std::string &to : { lo, std::string("10.255.255.1") }) {	// refused; nothing answers (or no route)
		const uint64_t t0 = device_ns();
		auto told = [&] { return since(t0) > 0.3; };
		CHECK(!fetch_shard(to, free_port(), buf, 3, 1u << 20, 20, none, told));
		CHECK(since(t0) < 0.6);
	}
}

TEST(given_up)
{
	const int p = server(1);	// 1 MB/s: 5 MB would take 5 s
	std::atomic<bool> stop{ false };
	std::thread t([&] {
		usleep(300000);
		stop = true;
	});
	const uint64_t t0 = device_ns();
	const bool ok = fetch_shard(lo, p, buf, 3, 5000000, 20, none, [&] { return stop.load(); });
	t.join();
	CHECK(!ok);
	CHECK(since(t0) < 1.5);
}

// a newer load gives up a fetch whose source took the connection and does not answer (a process
// stopped, a machine about to be gone): at once, not after the 20 s stall
TEST(given_up_before_the_answer)
{
	const int p = free_port();
	const int lfd = listen_on(lo, p);	// the kernel takes the connection; nobody answers
	std::atomic<bool> stop{ false };
	std::thread t([&] {
		usleep(300000);
		stop = true;
	});
	const uint64_t t0 = device_ns();
	const bool ok = fetch_shard(lo, p, buf, 3, 1u << 20, 20, none, [&] { return stop.load(); });
	t.join();
	close(lfd);
	CHECK(!ok);
	CHECK(since(t0) < 1.5);
}

TEST(source_dies)
{
	const int p = bad_source(1u << 20, false);
	const uint64_t t0 = device_ns();
	CHECK(!fetch_shard(lo, p, buf, 3, 4u << 20, 20, none, never));
	CHECK(since(t0) < 2);
}

TEST(source_stops)
{
	const int p = bad_source(1u << 20, true);
	const uint64_t t0 = device_ns();
	CHECK(!fetch_shard(lo, p, buf, 3, 4u << 20, 0.5, none, never));
	CHECK(since(t0) >= 0.45);
	CHECK(since(t0) < 2);
}

// a shard server destroyed while it serves a fetch: its threads end at once, the fetch fails
TEST(shard_server_ends)
{
	const int p = free_port();
	SharedDevice dev(CoreCosts{}, StorageSpec{ 1, 0 });
	auto *srv = new ShardServer(lo, p, buf, dev, 0, [](int q) { return q == 3; });	// 1 MB/s: 5 MB take 5 s
	srv->start();
	std::atomic<bool> ok{ true };
	std::thread t([&] { ok = fetch_shard(lo, p, buf, 3, 5000000, 20, none, never); });
	usleep(300000);
	const uint64_t t0 = device_ns();
	delete srv;
	CHECK(since(t0) < 1);
	t.join();
	CHECK(!ok);
}

TEST(load_stops)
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
TEST(load_gathers_mapped)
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
