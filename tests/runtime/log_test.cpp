// Tests of the process's log (runtime/log.h).
#include "runtime/log.h"

#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "tests/check.h"

using runtime::log_own_at_once;

// So many lines that writing them takes longer than the thousandth of a second that a line's time is given to.
TEST(log_gives_the_lines_logged_at_once_one_time)
{
	const std::vector<std::string> lines(20000, "a line");
	std::string path = "/tmp/log-XXXXXX";
	const int file = mkstemp(path.data()), own = dup(STDERR_FILENO);
	dup2(file, STDERR_FILENO);
	log_own_at_once(lines);
	dup2(own, STDERR_FILENO);
	close(own);
	close(file);
	size_t count = 0;
	std::set<std::string> different;
	std::ifstream written(path);
	for (std::string line; std::getline(written, line); count++)
		different.insert(line);
	unlink(path.c_str());
	CHECK(count == lines.size());
	CHECK(different.size() == 1 && different.begin()->ends_with(" a line"));
}
