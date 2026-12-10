// glibc's malloc on a node with little memory (a Duo has 200 MiB for it). By default, once a block
// of megabytes that had a mapping of its own is freed, blocks up to that size come from the heap,
// and the heap keeps what is freed; every thread can have an arena of its own. A node of the Duo's
// layout measured 187 MiB at ready with the defaults and 157 MiB with these: blocks of 128 KiB and
// more mapped and given back when freed, the heap trimmed at 128 KiB, one arena (a Duo has one core).
#pragma once
#if defined(__GLIBC__)
#include <malloc.h>
#endif

inline void tight_malloc()
{
#if defined(__GLIBC__)
	mallopt(M_MMAP_THRESHOLD, 128 << 10);	// fixed: not raised by what is freed
	mallopt(M_TRIM_THRESHOLD, 128 << 10);
	mallopt(M_ARENA_MAX, 1);
#endif
}

// what is freed goes back to the system now (after a share's load)
inline void trim_memory()
{
#if defined(__GLIBC__)
	malloc_trim(0);
#endif
}
