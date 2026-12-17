#include "runtime/node/rows.h"

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>

#include "base/clock.h"
#include "base/util.h"
#include "runtime/net.h"

using namespace base;
using namespace model;
using namespace protocol;

namespace runtime {

namespace {

constexpr uint32_t MAGIC = 0x57524e4f;	// "ONRW"

struct Ask {
	uint32_t magic, table, n;
};
struct Answer {
	uint32_t table, n;
};

void small_buffers(int fd)
{
	setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &ROWS_BUF, sizeof(ROWS_BUF));
	setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &ROWS_BUF, sizeof(ROWS_BUF));
}

} // namespace

RowServer::RowServer(const std::string &ip_, int port_, const std::vector<std::string> &paths,
		     const TableInfo tables[TAB_N], StorageSpec storage_)
	: ip(ip_), port(port_), rows(paths, tables), storage(storage_)
{
	for (int t = 0; t < TAB_N; t++)
		tab[t] = tables[t];
}

void RowServer::start()
{
	lfd = listen_on(ip, port);
	th = std::thread([this] { run(); });
}

RowServer::~RowServer()
{
	if (lfd < 0)
		return;
	stopping = true;
	shutdown(lfd, SHUT_RDWR);
	th.join();
	close(lfd);
}

void RowServer::run()
{
	std::vector<int> conns;
	std::vector<char> buf;
	while (!stopping) {
		std::vector<pollfd> q{ { lfd, POLLIN, 0 } };
		for (const int fd : conns)
			q.push_back({ fd, POLLIN, 0 });
		if (poll(q.data(), q.size(), host_ms(GIVE_UP_MS)) <= 0 || stopping)
			continue;
		std::vector<int> keep;
		for (size_t i = 1; i < q.size(); i++)
			if (!(q[i].revents & (POLLIN | POLLHUP | POLLERR)) || answer(conns[i - 1], buf))
				keep.push_back(conns[i - 1]);
			else
				close(conns[i - 1]);
		conns = std::move(keep);
		if (q[0].revents & POLLIN) {
			const int fd = accept4(lfd, nullptr, nullptr, SOCK_CLOEXEC);
			if (fd >= 0 && conns.size() < (size_t)ROWS_SERVED) {
				tune(fd);
				small_buffers(fd);
				const timeval tv = { ROWS_WAIT_MS / 1000, 0 };	// an asker that does not read: it goes
				setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
				conns.push_back(fd);
			} else if (fd >= 0)
				close(fd);	// busy: the asker asks the next
		}
	}
	for (const int fd : conns)
		close(fd);
}

bool RowServer::answer(int fd, std::vector<char> &buf)
{
	Ask a;
	auto stop = [this] { return stopping.load(); };
	if (!recv_all(fd, &a, sizeof(a), ROWS_WAIT_MS, stop) || a.magic != MAGIC)
		return false;
	const TableInfo *ti = a.table < TAB_N && tab[a.table].there ? &tab[a.table] : nullptr;
	const bool fits = ti && a.n > 0 && a.n <= ROWS_IDS_MOST && (uint64_t)a.n * ti->row_bytes <= ROWS_ASK_MOST;
	std::vector<int32_t> ids(fits ? a.n : 0);
	if (fits && !recv_all(fd, ids.data(), ids.size() * sizeof(int32_t), ROWS_WAIT_MS, stop))
		return false;
	bool ok = fits;
	for (const int32_t r : ids)
		ok = ok && r >= 0 && r < ti->n_rows;
	if (!ok) {
		const Answer no = { 0, 0 };
		send_all(fd, &no, sizeof(no));
		return false;
	}
	const uint64_t t0 = now_ns();
	buf.resize(sizeof(Answer) + ids.size() * ti->row_bytes);
	const Answer yes = { a.table, a.n };
	std::copy((const char *)&yes, (const char *)(&yes + 1), buf.data());
	rows.read((TableId)a.table, ids.data(), ids.size(), buf.data() + sizeof(Answer));
	// the storage's time for them: a read a row (the model's file stands for the storage, as for a node's own rows)
	const uint64_t due = t0 + storage.ns(ids.size(), buf.size() - sizeof(Answer));
	if (const uint64_t now = now_ns(); due > now)
		sleep_ns(due - now);
	return send_all(fd, buf.data(), buf.size());
}

RemoteRows::RemoteRows(std::vector<std::pair<std::string, int>> holders_, const TableInfo tables[TAB_N],
		       std::function<bool()> give_up_)
	: holders(std::move(holders_)), give_up(std::move(give_up_))
{
	for (int t = 0; t < TAB_N; t++)
		tab[t] = tables[t];
}

RemoteRows::~RemoteRows()
{
	if (fd >= 0)
		close(fd);
}

bool RemoteRows::read(TableId t, const int32_t *ids, size_t n, char *dst)
{
	std::lock_guard<std::mutex> g(mu);
	if (!tab[t].there)
		die("RemoteRows: table %s is not this node's", TABLE_NAMES[t]);
	const size_t most = std::min<size_t>(ROWS_IDS_MOST, ROWS_ASK_MOST / tab[t].row_bytes);
	for (size_t i = 0; i < n; i += most) {	// a question at a time
		const size_t k = std::min(most, n - i);
		if (!ask_round(t, ids + i, k, dst + i * tab[t].row_bytes))
			return false;
	}
	return true;
}

bool RemoteRows::ask_round(TableId t, const int32_t *ids, size_t n, char *dst)
{
	const uint64_t t0 = now_ns();
	for (size_t k = 0; !lost && k < holders.size(); k++) {
		if (give_up() || now_ns() - t0 > (uint64_t)ROWS_ROUND_MS * 1000000)
			break;
		const size_t h = (at + k) % holders.size();
		if (ask(h, t, ids, n, dst))
			return true;
	}
	lost = true;
	return false;
}

bool RemoteRows::ask(size_t h, TableId t, const int32_t *ids, size_t n, char *dst)
{
	if (h != at && fd >= 0) {
		close(fd);
		fd = -1;
	}
	at = h;
	if (fd < 0) {
		if ((fd = connect_once(holders[h].first, holders[h].second, ROWS_CONNECT_MS, give_up)) < 0)
			return false;
		small_buffers(fd);
	}
	const Ask a = { MAGIC, (uint32_t)t, (uint32_t)n };
	Answer got = { 0, 0 };
	const bool ok = send_all(fd, &a, sizeof(a)) && send_all(fd, ids, n * sizeof(int32_t)) &&
			recv_all(fd, &got, sizeof(got), ROWS_WAIT_MS, give_up) && got.table == (uint32_t)t &&
			got.n == (uint32_t)n && recv_all(fd, dst, n * tab[t].row_bytes, ROWS_WAIT_MS, give_up);
	if (!ok) {
		close(fd);
		fd = -1;
	}
	return ok;
}

}	// namespace runtime
