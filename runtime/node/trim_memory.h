// glibc's malloc on a node with little memory. By default it keeps freed blocks of megabytes in the heap, and gives
// every thread an arena of its own. Here a freed block goes back to the system, and there is one arena: the node has
// one core.
#pragma once
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace runtime {

inline void set_tight_malloc()
{
#if defined(__GLIBC__)
	mallopt(M_MMAP_THRESHOLD, 128 << 10);  // fixed: not raised by what is freed
	mallopt(M_TRIM_THRESHOLD, 128 << 10);
	mallopt(M_ARENA_MAX, 1);
#endif
}

// What is freed goes back to the system now (after a shard's load).
inline void trim_memory()
{
#if defined(__GLIBC__)
	malloc_trim(0);
#endif
}

}  // namespace runtime
