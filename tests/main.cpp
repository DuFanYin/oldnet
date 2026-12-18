// The main of every test program under tests/ (tests/CMakeLists.txt): it runs the tests its files registered
// (tests/check.h).
#include <string>

#include "tests/check.h"

int main(int, char **argv)
{
	const std::string path = argv[0];
	return tests::run(path.substr(path.rfind('/') + 1));
}
