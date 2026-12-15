// Small helpers shared by every part: fatal errors, formatted strings.
#pragma once
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace base {

[[noreturn]] inline void die(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fprintf(stderr, "%s: ", program_invocation_short_name);
	vfprintf(stderr, fmt, ap);
	fprintf(stderr, "\n");
	va_end(ap);
	exit(1);
}

// fmt formatted with ap, whole however long
inline std::string vstrf(const char *fmt, va_list ap)
{
	va_list aq;
	va_copy(aq, ap);
	const int n = vsnprintf(nullptr, 0, fmt, aq);
	va_end(aq);
	std::string s(n > 0 ? n : 0, '\0');
	vsnprintf(s.data(), s.size() + 1, fmt, ap);
	return s;
}

inline std::string strf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
inline std::string strf(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	std::string s = vstrf(fmt, ap);
	va_end(ap);
	return s;
}

}	// namespace base
