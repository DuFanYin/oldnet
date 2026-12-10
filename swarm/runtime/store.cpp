#include "swarm/runtime/store.h"

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <ctime>
#include <fstream>

#include "model/util.h"
#include "swarm/net/net.h"

static bool write_whole(const std::string &path, const void *data, size_t n)
{
	const std::string tmp = path + ".tmp";
	FILE *f = fopen(tmp.c_str(), "wb");
	if (!f)
		return false;
	const bool ok = fwrite(data, 1, n, f) == n;
	if (fclose(f) != 0 || !ok || rename(tmp.c_str(), path.c_str()) != 0) {
		unlink(tmp.c_str());
		return false;
	}
	return true;
}

DiskStore::DiskStore(const std::string &run_dir, int id, const std::set<int> &first_stores)
{
	dir = run_dir + "/n" + std::to_string(id);
	mkdir(run_dir.c_str(), 0755);
	mkdir(dir.c_str(), 0755);
	mkdir((dir + "/saves").c_str(), 0755);
	{
		std::ifstream f(dir + "/inc");
		f >> inc;
	}
	inc++;
	const std::string s = std::to_string(inc) + "\n";
	if (!write_whole(dir + "/inc", s.data(), s.size()))
		die("cannot write %s/inc", dir.c_str());
	std::ifstream f(dir + "/stores");
	if (f) {
		int q;
		while (f >> q)
			stores.insert(q);
	} else
		set_stores(first_stores);
	// the saves held, with when each was put there (on this host's clock: its age only matters)
	if (DIR *d = opendir((dir + "/saves").c_str())) {
		const uint64_t now = now_ns();
		timespec wall;
		clock_gettime(CLOCK_REALTIME, &wall);
		const uint64_t wall_ns = (uint64_t)wall.tv_sec * 1000000000ULL + wall.tv_nsec;
		while (dirent *e = readdir(d)) {
			unsigned c;
			int q, st;
			char tail;
			if (sscanf(e->d_name, "%u_%d_%d%c", &c, &q, &st, &tail) != 3)
				continue;
			struct stat sb;
			if (stat((dir + "/saves/" + e->d_name).c_str(), &sb) != 0)
				continue;
			const uint64_t put = (uint64_t)sb.st_mtim.tv_sec * 1000000000ULL + sb.st_mtim.tv_nsec;
			const uint64_t age = wall_ns > put ? wall_ns - put : 0;
			held.push_back(SaveHeld{ c, q, st, now > age ? now - age : 0 });
		}
		closedir(d);
	}
	writer = std::thread(&DiskStore::write_loop, this);
}

void DiskStore::set_stores(const std::set<int> &s)
{
	{
		std::lock_guard<std::mutex> g(mu);
		stores = s;
	}
	std::string text;
	for (int q : s)
		text += std::to_string(q) + "\n";
	if (!write_whole(dir + "/stores", text.data(), text.size()))
		die("cannot write %s/stores", dir.c_str());
}

bool DiskStore::holds(int seat) const
{
	std::lock_guard<std::mutex> g(mu);
	return stores.count(seat) > 0;
}

DiskStore::~DiskStore()
{
	{
		std::lock_guard<std::mutex> g(wmu);
		stop = true;
	}
	wcv.notify_all();
	if (writer.joinable())
		writer.join();
}

std::string DiskStore::save_path(uint32_t conv, int seat, int32_t step) const
{
	return dir + "/saves/" + std::to_string(conv) + "_" + std::to_string(seat) + "_" + std::to_string(step);
}

bool DiskStore::save_put(uint32_t conv, int seat, int32_t step, std::vector<char> &&data)
{
	auto d = std::make_shared<const std::vector<char>>(std::move(data));
	const std::string p = save_path(conv, seat, step);
	{
		std::lock_guard<std::mutex> g(wmu);
		const uint64_t id = ++next_id;
		unwritten[p] = { id, d };
		ops.push_back(Op{ id, p, d });
	}
	wcv.notify_one();
	return true;
}

bool DiskStore::save_get(uint32_t conv, int seat, int32_t step, std::vector<char> &data)
{
	const std::string p = save_path(conv, seat, step);
	{
		std::lock_guard<std::mutex> g(wmu);
		auto it = unwritten.find(p);
		if (it != unwritten.end()) {
			data = *it->second.second;
			return true;
		}
	}
	std::ifstream f(p, std::ios::binary);
	if (!f)
		return false;
	data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
	return true;
}

void DiskStore::save_drop(uint32_t conv, int seat, int32_t step)
{
	const std::string p = save_path(conv, seat, step);
	{
		std::lock_guard<std::mutex> g(wmu);
		unwritten.erase(p);
		ops.push_back(Op{ ++next_id, p, nullptr });
	}
	wcv.notify_one();
}

size_t DiskStore::waiting() const
{
	std::lock_guard<std::mutex> g(wmu);
	return unwritten.size();
}

void DiskStore::flush()
{
	std::unique_lock<std::mutex> l(wmu);
	const uint64_t upto = next_id;
	done_cv.wait(l, [&] { return done_id >= upto; });
}

void DiskStore::write_loop()
{
	for (;;) {
		Op op;
		{
			std::unique_lock<std::mutex> l(wmu);
			wcv.wait(l, [&] { return stop || !ops.empty(); });
			if (ops.empty())
				return;
			op = std::move(ops.front());
			ops.pop_front();
			if (op.data) {
				auto it = unwritten.find(op.path);
				if (it == unwritten.end() || it->second.first != op.id) {	// dropped or put again
					done_id = op.id;
					done_cv.notify_all();
					continue;
				}
			}
		}
		if (!op.data) {
			unlink(op.path.c_str());
		} else {
			const uint64_t t = now_ns();
			const bool ok = write_whole(op.path, op.data->data(), op.data->size());
			const uint64_t ns = now_ns() - t;
			size_t left;
			{
				std::lock_guard<std::mutex> g(wmu);
				auto it = unwritten.find(op.path);
				if (it != unwritten.end() && it->second.first == op.id)
					unwritten.erase(it);
				left = unwritten.size();
			}
			const std::string name = op.path.substr(op.path.rfind('/') + 1);
			char buf[200];
			if (!ok)
				snprintf(buf, sizeof(buf), "save %s (%zu bytes) could not be written", name.c_str(), op.data->size());
			else if (ns >= SLOW_WRITE_NS)
				snprintf(buf, sizeof(buf), "save %s (%zu bytes) written in %.3f s, %zu waiting", name.c_str(),
					 op.data->size(), ns / 1e9, left);
			else
				buf[0] = 0;
			if (buf[0] && log)
				log(buf);
		}
		{
			std::lock_guard<std::mutex> g(wmu);
			done_id = op.id;
		}
		done_cv.notify_all();
	}
}
