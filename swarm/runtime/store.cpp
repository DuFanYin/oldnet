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
}

void DiskStore::set_stores(const std::set<int> &s)
{
	stores = s;
	std::string text;
	for (int q : s)
		text += std::to_string(q) + "\n";
	if (!write_whole(dir + "/stores", text.data(), text.size()))
		die("cannot write %s/stores", dir.c_str());
}

std::string DiskStore::save_path(uint32_t conv, int seat, int32_t step) const
{
	return dir + "/saves/" + std::to_string(conv) + "_" + std::to_string(seat) + "_" + std::to_string(step);
}

bool DiskStore::save_put(uint32_t conv, int seat, int32_t step, const std::vector<char> &data)
{
	return write_whole(save_path(conv, seat, step), data.data(), data.size());
}

bool DiskStore::save_get(uint32_t conv, int seat, int32_t step, std::vector<char> &data)
{
	std::ifstream f(save_path(conv, seat, step), std::ios::binary);
	if (!f)
		return false;
	data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
	return true;
}

void DiskStore::save_drop(uint32_t conv, int seat, int32_t step)
{
	unlink(save_path(conv, seat, step).c_str());
}
