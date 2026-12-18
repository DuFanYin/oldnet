// The tables' rows across the network (model/tables.h: the token embeddings, the PLE n-gram table). A stage's tables
// (those its layers read: Layout::table_stages) are in the storage of the nodes that hold a shard of it by the
// layout, once each (Layout::holds_tables); a fetch moves a shard's weights alone. A node on a shard of such a stage
// whose storage does not hold them reads each step's rows from one whose does: a question and its answer on a TCP connection kept for the next, at that node's
// plan port + rows_port_offset (apart from the shards' fetches, which rows must not wait behind).
//
//   asked:    "ONRW", u32 table, u32 n, then n i32 rows
//   answered: u32 table, u32 n, then the n rows' bytes as stored; or u32 0, u32 0 (refused: a table or row not
//             in the model, more than a question may ask), and the connection closed
// A step's rows of a table go in questions of at most rows_ask_most bytes and rows_ids_most rows each.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "device/shared_device.h"
#include "model/tables.h"
#include "protocol/layout.h"

namespace runtime {

constexpr int rows_port_offset = 2000;
constexpr int rows_served = 2;		// connections a node serves at once; one more is closed at once
constexpr uint64_t rows_ask_most = 128 << 10;	// the bytes of rows one question may ask for
constexpr uint32_t rows_ids_most = 4096;	// ... the rows
// A connection's socket buffers, each way (doubled by the kernel, charged to the node's memory: runtime/node/budget.h):
// a question's answer goes through them at the link's rate (100 Mbit x 2 ms is 25 KB)
constexpr int rows_buf = 16 << 10;
constexpr int rows_wait_ms = 5000;	// an answer not under way this long: the node asked is taken as failed
constexpr int rows_connect_ms = 3000;	// ... a connection not made this long
constexpr int rows_round_ms = 15000;	// a round of the nodes that hold the tables, at most: then the rows are not had

// The rows of this node's storage, given to whoever asks: one thread, the questions answered one at a time as
// the device's storage reads them in its turn (a read a row, at its latency and rate: device/shared_device.h), at most rows_served
// connections. Destroyed, it takes no more; its thread ends first.
struct RowServer {
	RowServer(const std::string &ip, int port, const std::vector<std::string> &paths, const model::TableInfo tables[model::tab_n],
		  device::SharedDevice &shared);
	~RowServer();
	void start();
	// what it holds besides its sockets' buffers, at most: one question's rows and their answer (runtime/node/budget.h)
	static uint64_t buffer_most() { return rows_ask_most + 8 + rows_ids_most * sizeof(int32_t); }

private:
	std::string ip;
	int port;
	model::FileRows rows;
	model::TableInfo tab[model::tab_n];
	device::SharedDevice &shared;
	int lfd = -1;
	std::atomic<bool> stopping{ false };
	std::thread th;
	void run();
	bool answer(int fd, std::vector<char> &buf);	// one question on fd; false: the connection goes
};

// A step's rows read from the nodes that hold the tables (RowSource for a Runner: it waits on them, the CPU let
// go meanwhile). They are asked in one order: those under this node's access switch first, then round from
// where this node's number puts it; the one that last answered first. One that cannot be reached, refuses or
// does not answer in time is left for the next; when a round of them has none, or has taken rows_round_ms, or
// give_up() said so, the rows are not had (read is false, and failed() says so from then on).
struct RemoteRows : model::RowSource {
	// locations: (ip, port) of each node that holds the tables, in the order they are asked
	RemoteRows(std::vector<std::pair<std::string, int>> locations, const model::TableInfo tables[model::tab_n],
		   std::function<bool()> give_up);
	~RemoteRows() override;
	bool read(model::TableId t, const int32_t *ids, size_t n, char *dst) override;
	bool waits() const override { return true; }
	bool failed() const { return lost; }

private:
	std::vector<std::pair<std::string, int>> locations;
	model::TableInfo tab[model::tab_n];
	std::function<bool()> give_up;
	std::mutex mu;			// one question at a time: two requests' steps may wait on rows at once
	size_t at = 0;			// the holder asked last (its connection: fd)
	int fd = -1;
	std::atomic<bool> lost{ false };
	bool ask_round(model::TableId t, const int32_t *ids, size_t n, char *dst);	// one question, of each in turn
	bool ask(size_t h, model::TableId t, const int32_t *ids, size_t n, char *dst);
};

}	// namespace runtime
